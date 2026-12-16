import { expect, test } from '@playwright/test';

const query = 'space station mystery';
const title = 'The Europa Signal';

test('the API searches the seeded catalog and the UI renders the result', async ({ request, page }) => {
  const apiURL = process.env.E2E_API_URL || 'http://127.0.0.1:18000';
  const requestParams = {
    user_id: 'e2e-api',
    query,
    use_llm_intent: 'false',
    ann_backend_override: 'elasticsearch',
  };
  const response = await request.get(`${apiURL}/recommend`, { params: requestParams });
  expect(response.ok(), await response.text()).toBeTruthy();
  expect((await response.json()).items).toEqual(expect.arrayContaining([
    expect.objectContaining({ title }),
  ]));

  const metrics = await request.get(`${apiURL}/healthz/metrics`);
  expect(metrics.ok()).toBeTruthy();
  expect((await metrics.json()).histograms['recommend.elasticsearch_knn_latency_ms'].count)
    .toBeGreaterThan(0);

  await page.goto('/');
  await page.getByPlaceholder('e.g., u1').fill('e2e-browser');
  await page.getByPlaceholder('What kind of movie or show are you looking for?').fill(query);
  await page.getByLabel('Use structured intent parsing').uncheck();
  const browserResponse = page.waitForResponse((result) =>
    new URL(result.url()).pathname === '/recommend' && result.request().method() === 'GET',
  );
  await page.getByRole('button', { name: 'Get Recommendations' }).click();
  expect((await browserResponse).ok()).toBeTruthy();
  await expect(page.getByText(title, { exact: true })).toBeVisible();
});
