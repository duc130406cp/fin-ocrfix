import { defineConfig } from "@playwright/test"

const mockOnly = process.env.DEMO_E2E_MOCK_ONLY === "1"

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
    ...(!mockOnly ? [{
      command: "python -X utf8 demo/api/app.py --port 8017 --max-loaded-models 1",
      cwd: "../..",
      url: "http://127.0.0.1:8017/api/health",
      reuseExistingServer: !process.env.CI,
      timeout: 120000,
    }] : []),
    {
      command: mockOnly ? "npm run dev -- --hostname 127.0.0.1 -p 3017" : "npm run start -- --hostname 127.0.0.1 -p 3017",
      url: "http://127.0.0.1:3017",
      env: { DEMO_API_URL: "http://127.0.0.1:8017" },
      reuseExistingServer: !process.env.CI,
      timeout: 120000,
    },
  ],
})
