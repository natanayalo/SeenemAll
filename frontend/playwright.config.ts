import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  outputDir: process.env.E2E_OUTPUT_DIR || '../.tmp/e2e/playwright',
  timeout: 60_000,
  use: {
    baseURL: process.env.E2E_FRONTEND_URL || 'http://127.0.0.1:13000',
    browserName: 'chromium',
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
});
