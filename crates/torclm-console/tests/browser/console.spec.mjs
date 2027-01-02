// The console's screens in a real browser, against the mock engine: they load with no console
// error and no request outside the origin, move with the keyboard, stop moving under reduced
// motion, and show each chart as a table on demand.
import { expect, test } from '@playwright/test';

/** Records console errors and every request the page makes. */
function watch(page) {
  const errors = [];
  const requests = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('request', (r) => requests.push(r.url()));
  // A file the page needs and does not get (a module, a font) fails here by name.
  const missing = [];
  page.on('response', (r) => {
    if (r.status() >= 400) missing.push(`${r.status()} ${r.url()}`);
  });
  return { errors, requests, missing };
}

function sameOrigin(requests, base) {
  const origin = new URL(base).origin;
  return requests.filter((u) => !u.startsWith('data:') && new URL(u).origin !== origin);
}

test('both screens load, no console error, nothing outside the origin', async ({ page, baseURL }) => {
  const seen = watch(page);
  await page.goto('/console/');
  await page.waitForLoadState('networkidle').catch(() => {});
  expect(seen.missing).toEqual([]);
  await expect(page.getByRole('heading', { level: 1, name: 'How the server is doing' })).toBeVisible();
  await expect(page.locator('.status')).toContainText('healthy');
  await expect(page.locator('.tile')).toHaveCount(6);
  await expect(page.locator('.card')).toHaveCount(6);
  // A few seconds of history: the output tile shows a number.
  await expect(page.locator('.tile').first().locator('.tile-value')).not.toHaveText(/^–/, { timeout: 10_000 });
  await page.getByRole('link', { name: 'Observe' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Three ways out, nothing kept' })).toBeVisible();
  await expect(page.locator('.feed li .type').first()).toBeVisible({ timeout: 10_000 });
  await expect(page.locator('#o-events ~ .state')).toContainText('reader');
  expect(seen.errors).toEqual([]);
  expect(sameOrigin(seen.requests, baseURL)).toEqual([]);
});

test('every console response carries the strict CSP', async ({ request }) => {
  for (const path of ['/console/', '/console/app.js', '/console/api/session', '/console/api/nope', '/console/nope.js']) {
    const r = await request.get(path);
    const csp = r.headers()['content-security-policy'];
    expect(csp, path).toContain("default-src 'none'");
    expect(csp, path).toContain("script-src 'self'");
    expect(csp, path).not.toContain('unsafe');
  }
});

test('keyboard: navigate, open a chart with Enter, close with Escape, focus returns', async ({ page }) => {
  await page.goto('/console/');
  await expect(page.locator('.card')).toHaveCount(6);
  const plot = page.locator('[data-chart=ttft] .plot');
  await plot.focus();
  await page.keyboard.press('Enter');
  const dialog = page.getByRole('dialog', { name: 'Time to first token' });
  await expect(dialog).toBeVisible();
  // Arrows move along the line in the enlarged chart.
  await page.locator('dialog .plot').focus();
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(plot).toBeFocused();
  // Space opens it too.
  await plot.press(' ');
  await expect(page.locator('dialog[open]')).toHaveCount(1);
  await page.getByRole('button', { name: 'Close' }).click();
  await expect(dialog).toBeHidden();
  // Tab reaches the navigation and the range buttons.
  await page.getByRole('link', { name: 'Observe' }).focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/#\/observe$/);
});

test('reduced motion stops the animation', async ({ browser }) => {
  const context = await browser.newContext({ reducedMotion: 'reduce' });
  const page = await context.newPage();
  await page.goto('/console/');
  await expect(page.locator('html')).toHaveAttribute('data-motion', 'reduced');
  await page.waitForTimeout(2500);
  const moving = await page.evaluate(() => {
    const dot = document.querySelector('.dot.live');
    const glides = [...document.querySelectorAll('.glide')];
    return {
      dot: dot ? getComputedStyle(dot).animationName : 'none',
      transitions: glides.filter((g) => getComputedStyle(g).transitionDuration !== '0s').length,
      transforms: glides.filter((g) => getComputedStyle(g).transform !== 'none').length,
      animations: document.getAnimations().length,
    };
  });
  expect(moving).toEqual({ dot: 'none', transitions: 0, transforms: 0, animations: 0 });
  await context.close();
});

test('full motion animates (the control for the test above)', async ({ page }) => {
  await page.goto('/console/');
  await expect(page.locator('html')).toHaveAttribute('data-motion', 'full');
  await expect.poll(() => page.evaluate(() => document.getAnimations().length), { timeout: 10_000 }).toBeGreaterThan(0);
});

test('a chart shows as a table and back', async ({ page }) => {
  await page.goto('/console/');
  const card = page.locator('[data-chart=tput]');
  await page.waitForTimeout(2500);
  await card.getByRole('button', { name: 'Table' }).click();
  const table = card.getByRole('table');
  await expect(table).toBeVisible();
  await expect(table.locator('tbody tr').first()).toBeVisible();
  await expect(card.locator('svg path.line-a')).toHaveCount(0);
  await card.getByRole('button', { name: 'Chart' }).click();
  await expect(card.locator('svg path.line-a')).toHaveCount(1);
});

test('narrow screen: no horizontal scroll at 360 px', async ({ browser }) => {
  const context = await browser.newContext({ viewport: { width: 360, height: 800 } });
  const page = await context.newPage();
  for (const path of ['/console/', '/console/#/observe']) {
    await page.goto(path);
    await page.waitForTimeout(1500);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(wide, path).toBeLessThanOrEqual(0);
  }
  await context.close();
});
