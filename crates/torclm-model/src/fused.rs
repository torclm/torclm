//! Fused weights: tensors of a checkpoint loaded back to back into one region of the arena, so
//! one matrix product reads them in one pass (a layer's query, key and value projections as one
//! `[q + k + v][hidden]` matrix; its gate and up projections as one
//! `[2 x intermediate][hidden]`).
//!
//! The checkpoint does not change: every tensor keeps its name, its file, its shape check and its
//! own entry in the [`WeightMap`](crate::WeightMap). Only where it lands in the arena moves. A
//! family names its fused weights ([`Family::fused_weights`](crate::Family::fused_weights));
//! [`Family::loadable`](crate::Family::loadable) attaches them to the checkpoint it hands to
//! [`load`](crate::load), which gives each fused weight one region of the members' summed size
//! (starting at a multiple of 256 bytes, like every region) and places each member right after
//! the previous one, in the order named. It takes no extra memory: one padding for the fused
//! weight instead of one per member, so [`Checkpoint::device_bytes`] stays an upper bound.

use std::collections::BTreeSet;

use crate::{Checkpoint, LoadError};

/// One fused weight: the tensors `members`, in this order, back to back in one region named
/// `name`. Members that are matrices of the same row width make one matrix with their rows
/// stacked; that is the family's business, the loader places bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedWeight {
    /// The region's name in the [`WeightMap`](crate::WeightMap)'s `fused` map; not a tensor name.
    pub name: String,
    /// The checkpoint tensors it holds, in order.
    pub members: Vec<String>,
}

impl Checkpoint {
    /// This checkpoint with `fused` as its fused weights (replacing any it had). Refused
    /// ([`LoadError::FusedWeight`]) when a fused weight has no member, shares its name with a
    /// tensor or another fused weight, or names a tensor twice (in one fused weight or in two);
    /// [`LoadError::UnknownTensor`] when a member is not in the checkpoint.
    pub fn with_fused(&self, fused: Vec<FusedWeight>) -> Result<Checkpoint, LoadError> {
        check_fused(self, &fused)?;
        let mut ckpt = self.clone();
        ckpt.fused = fused;
        Ok(ckpt)
    }
}

/// The checks of [`Checkpoint::with_fused`], also run by the loader before it places anything.
pub(crate) fn check_fused(ckpt: &Checkpoint, fused: &[FusedWeight]) -> Result<(), LoadError> {
    let refused = |name: &str, detail: String| LoadError::FusedWeight {
        name: name.to_string(),
        detail,
    };
    let mut names = BTreeSet::new();
    let mut members = BTreeSet::new();
    for weight in fused {
        if weight.members.is_empty() {
            return Err(refused(&weight.name, "it has no member".to_string()));
        }
        if ckpt.tensors.contains_key(&weight.name) || !names.insert(weight.name.as_str()) {
            return Err(refused(
                &weight.name,
                "the name is already a tensor's or another fused weight's".to_string(),
            ));
        }
        for member in &weight.members {
            if !ckpt.tensors.contains_key(member) {
                return Err(LoadError::UnknownTensor {
                    tensor: member.clone(),
                });
            }
            if !members.insert(member.as_str()) {
                return Err(refused(
                    &weight.name,
                    format!("tensor `{member}` is named twice"),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{Dtype, TensorInfo};

    fn ckpt(names: &[&str]) -> Checkpoint {
        Checkpoint {
            dir: PathBuf::from("."),
            tensors: names
                .iter()
                .map(|&n| {
                    let info = TensorInfo {
                        name: n.to_string(),
                        dtype: Dtype::U8,
                        shape: vec![4],
                        file: PathBuf::from("a.st"),
                        offset: 0,
                        bytes: 4,
                        inverted: false,
                    };
                    (n.to_string(), info)
                })
                .collect(),
            fused: Vec::new(),
            host: Default::default(),
        }
    }

    fn fused(name: &str, members: &[&str]) -> FusedWeight {
        FusedWeight {
            name: name.to_string(),
            members: members.iter().map(|m| m.to_string()).collect(),
        }
    }

    #[test]
    fn a_valid_set_is_attached_and_bad_ones_are_refused_by_name() {
        let c = ckpt(&["q", "k", "v", "g", "u"]);
        let good = vec![fused("qkv", &["q", "k", "v"]), fused("gu", &["g", "u"])];
        assert_eq!(c.with_fused(good.clone()).unwrap().fused, good);
        let reason = |set: Vec<FusedWeight>| c.with_fused(set).unwrap_err().to_string();
        assert!(reason(vec![fused("e", &[])]).contains("no member"));
        assert!(reason(vec![fused("q", &["k"])]).contains("already"));
        assert!(reason(vec![fused("a", &["k"]), fused("a", &["v"])]).contains("already"));
        assert!(reason(vec![fused("a", &["k", "k"])]).contains("`k` is named twice"));
        assert!(reason(vec![fused("a", &["k"]), fused("b", &["k"])]).contains("named twice"));
        assert!(matches!(
            c.with_fused(vec![fused("a", &["x"])]),
            Err(LoadError::UnknownTensor { tensor }) if tensor == "x"
        ));
    }
}
