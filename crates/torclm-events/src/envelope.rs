//! The envelope: each event is one CloudEvents 1.0 event in JSON structured mode (the
//! CloudEvents JSON Event Format), carried as one SSE event whose `event:` field is the short
//! type and whose `id:` is the position to resume from.

use serde::Serialize;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

use crate::data::EventData;
use crate::{DATASCHEMA_BASE, TYPE_PREFIX};

/// A CloudEvents 1.0 event, JSON structured mode.
#[derive(Debug, Serialize)]
struct CloudEvent<'a> {
    specversion: &'static str,
    id: &'a str,
    source: &'a str,
    #[serde(rename = "type")]
    kind: String,
    time: String,
    datacontenttype: &'static str,
    dataschema: String,
    data: &'a EventData,
}

/// The event's time (RFC 3339, UTC, microseconds) from Unix microseconds.
pub fn rfc3339(unix_us: u64) -> String {
    let nanos = i128::from(unix_us) * 1000;
    OffsetDateTime::from_unix_timestamp_nanos(nanos)
        .ok()
        .and_then(|t| t.format(&Rfc3339).ok())
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".to_string())
}

/// One event as an SSE frame's parts: the `event:` name, the `id:` and the `data:` JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// The short type (`step.decode`).
    pub event: &'static str,
    /// The SSE id: the sequence number a reconnecting reader resumes after.
    pub id: String,
    /// The CloudEvents JSON.
    pub data: String,
}

/// Wraps `data` in its envelope. `ce_id` is the CloudEvents id (unique per `source`: the
/// sequence number for engine events, a connection-scoped id for `hello` and `stream.gap`),
/// `source` the producer's instance (`torclm/<random id>`, never a host name), `unix_us` when
/// the event happened.
pub fn frame(data: &EventData, ce_id: &str, source: &str, unix_us: u64) -> Frame {
    let kind = data.kind();
    let event = CloudEvent {
        specversion: "1.0",
        id: ce_id,
        source,
        kind: format!("{TYPE_PREFIX}{kind}"),
        time: rfc3339(unix_us),
        datacontenttype: "application/json",
        dataschema: format!("{DATASCHEMA_BASE}{kind}.schema.json"),
        data,
    };
    Frame {
        event: kind,
        id: data.seq().to_string(),
        // Every field serializes (strings, numbers, lists of them): this cannot fail.
        data: serde_json::to_string(&event).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::RequestFirstToken;

    #[test]
    fn the_time_is_rfc3339_utc() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            rfc3339(1_798_761_600_000_123),
            "2027-01-01T00:00:00.000123Z"
        );
    }

    #[test]
    fn an_event_is_a_structured_cloudevent() {
        let data = EventData::RequestFirstToken(RequestFirstToken {
            seq: 7,
            req: "chatcmpl-1".to_string(),
            ttft_ms: 12.5,
        });
        let f = frame(&data, "7", "torclm/abc", 0);
        assert_eq!(f.event, "request.first_token");
        assert_eq!(f.id, "7");
        let v: serde_json::Value = serde_json::from_str(&f.data).unwrap();
        assert_eq!(v["specversion"], "1.0");
        assert_eq!(v["type"], "dev.torclm.engine.request.first_token");
        assert_eq!(
            v["dataschema"],
            "https://torclm.dev/spec/events/v1/request.first_token.schema.json"
        );
        assert_eq!(v["data"]["ttft_ms"], 12.5);
    }
}
