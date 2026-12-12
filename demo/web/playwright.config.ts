import { defineConfig } from "@playwright/test"

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  timeout: 120000,
  use: {
    baseURL: "http://127.0.0.1:3017",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "on",
    viewport: { width: 1440, height: 1000 },
  },
  webServer: [
    {
      command: "python -X utf8 demo/api/app.py --port 8017 --max-loaded-models 1",
      cwd: "../..",
      url: "http://127.0.0.1:8017/api/health",
      reuseExistingServer: !process.env.CI,
      timeout: 120000,
    },
    {
      command: "npm run start -- --hostname 127.0.0.1 -p 3017",
      url: "http://127.0.0.1:3017",
      env: { DEMO_API_URL: "http://127.0.0.1:8017" },
      reuseExistingServer: !process.env.CI,
      timeout: 120000,
    },
  ],
})
