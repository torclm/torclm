// The console, served by the mock engine (`torclm-mock --console`), in headless Chromium.
// TORCLM_MOCK_BIN names the built mock (default: the workspace's debug build).
import { defineConfig } from '@playwright/test';

const bin = process.env.TORCLM_MOCK_BIN ?? '../../../../target/debug/torclm-mock';
const port = Number(process.env.TORCLM_CONSOLE_PORT ?? 8391);

export default defineConfig({
  testDir: '.',
  testMatch: '*.spec.mjs',
  timeout: 60_000,
  retries: 0,
  workers: 1,
  reporter: 'list',
  use: { baseURL: `http://127.0.0.1:${port}`, browserName: 'chromium', viewport: { width: 1440, height: 1100 } },
  webServer: {
    command: `${bin} --scenario eagle3 --console --port ${port}`,
    url: `http://127.0.0.1:${port}/health`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
