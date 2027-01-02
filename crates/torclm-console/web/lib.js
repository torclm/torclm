// The one import point of the vendored libraries (pinned by SHA-256 in vendor.lock): Preact,
// its hooks, and htm for JSX-like templates without a build step.
import { h, render } from './vendor/preact-11.3.0.module.js';
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from './vendor/preact-hooks-11.3.0.module.js';
import htm from './vendor/htm-3.1.1.module.js';

export const html = htm.bind(h);
export { render, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState };
