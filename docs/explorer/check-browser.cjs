/* Optional Playwright check. The page itself and its build have no Node dependency. */
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {join} = require("node:path");
const {chromium} = require("playwright");

const pageURL = pathToFileURL(join(__dirname, "index.html")).href;

async function check(browser) {
  const errors = [];
  const page = await browser.newPage({reducedMotion:"reduce", offline:true});
  page.setDefaultTimeout(12000);
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => {
    if (/^https?:/.test(request.url())) errors.push(request.url());
  });
  const visible = selector => page.locator(selector).waitFor({state:"visible"});
  const read = selector => page.locator(selector).textContent();
  const click = selector => page.locator(selector).click();
  async function move(selector, n) {
    await page.locator(selector).evaluate((el, value) => {
      el.value = value;
      el.dispatchEvent(new Event("input", {bubbles:true}));
    }, n);
  }
  async function visit(hash, selector) {
    await page.goto(pageURL + "#" + hash);
    await visible(selector);
  }

  await page.goto(pageURL);
  await visible("#book.ready #essay");
  await page.keyboard.press("Tab");
  assert.equal(await page.locator(":focus").getAttribute("href"), "#reading");
  await page.keyboard.press("Enter");
  assert.equal(await page.locator(":focus").getAttribute("id"), "reading");
  assert.match(await read("#reply-a mark"), /third/);
  assert.match(await read("#reply-b mark"), /second/);
  await click("#replay");
  await visible("#reply-a mark");
  await click("#jump");
  assert.equal(await read("#position"), "12 / 32");
  await move("#cursor", 11);
  assert.equal(await read("#reply-a"), await read("#reply-b"));
  const scrubY = () => page.locator("#cursor").evaluate(el => el.getBoundingClientRect().y + scrollY);
  const startY = await scrubY();
  await move("#cursor", 32);
  assert.equal(await scrubY(), startY);
  assert.equal(await read("#reply-tail"), "It is located in the south of France, on the banks of the");
  assert.equal((await read("#reply-a")).replace("third", "second"), await read("#reply-b"));
  await click("#advance");
  assert.equal(await read("#choice"), ".");
  await move("#calls", 8);
  assert.equal(await read("#repeat-rows"), "68 rows");
  assert.equal(await read("#cache-rows"), "12 rows");
  await click("#lead-options [value='4']");
  assert.match(await read("#lead-result"), /tie/);
  await click("#lead-options [value='11']");
  assert.match(await read("#lead-result"), /third/);
  const before = await page.evaluate(() => scrollY);
  await click("#margin a");
  await visible("#census");
  assert.equal(await page.locator("#decisions i").count(), 192);
  assert.equal(await page.locator("#decisions .changed").count(), 1);
  assert.equal(await read("#decision-reply mark"), "third");
  await click("#decisions>div:nth-child(2) button");
  assert.equal(await read("#decision-id"), "2086");
  assert.equal(await read("#decision-reply mark"), "second");
  await click("#decisions>div:nth-child(3) i:nth-child(7)");
  assert.equal(await read("#decision-reply mark"), "he");
  assert.match(await read("#decision-reply"), /two-wheeled vehicle/);
  await click("#decisions>div:nth-child(5) button");
  await move("#decision-token", 32);
  assert.equal(await read("#decision-reply"), "☕".repeat(32));
  assert.equal(await read("#decision-reply mark"), "☕");
  await page.goBack();
  await visible("#margin");
  assert.ok(Math.abs(before - await page.evaluate(() => scrollY)) < 3, "Return to the same paragraph");
  await click("#wait-options [value='16']");
  assert.match(await read("#wait-result"), /74\.0.*136\.3/);
  await click("#order-options [value='1']");
  assert.equal(await read("#ending mark"), "the");
  await move("#lane", 31);
  assert.match(await read("#lane-indices"), /124, 125, 126, 127/);
  assert.equal(await page.locator("#products .contiguous").count(), 4);
  await click("#order-options [value='0']");
  assert.match(await read("#lane-indices"), /31, 63, 95, 127/);
  assert.equal(await page.locator("#split-strip .changed").count(), 1);
  assert.equal(await page.locator("#sum-strip .changed").count(), 24);
  await click("#paris a[href='#reordered']");
  await move("#fixed-call", 20);
  assert.match(await read("#fixed-result"), /151,157.*both chose ID 11/);

  await visit("rerun", "#rerun");
  assert.equal(await read("#rerun-whole mark"), "Europe");
  assert.equal(await read("#rerun-split mark"), "the");
  assert.equal(await page.locator("#rerun-strip .changed").count(), 24);
  await click("#rerun-options [value='0']");
  assert.equal(await read("#rerun-whole mark"), "third");
  assert.equal(await read("#rerun-split mark"), "second");
  assert.equal(await page.locator("#rerun-strip .changed").count(), 1);
  await visit("builds", "#builds");
  assert.equal(await page.locator(".builds tbody tr").count(), 11);
  await visit("experiments", "#experiments");
  await click("#experiments h2 a[href='#arithmetic']");
  await visible("#duplicates");
  assert.match(await read("#probe-result"), /Row 5 differs/);
  await click("#probe-keys [value='6']");
  await move("#query-count", 2);
  assert.match(await read("#probe-result"), /768 products.*Rows 1, 2/);
  await click("#sum-index [value='2']");
  assert.match(await read("#sum-result"), /reference is closer/);
  await click("#layer-options [value='4']");
  assert.match(await read("#layer-result"), /inconclusive/);
  for (const value of [0, 1, 2]) {
    await click(`#tree-options [value='${value}']`);
    assert.match(await read("#tree-result"), /ID 3 wins/);
    assert.equal(await read("#comparison-steps span:last-child b"), "3");
  }
  await click("#tree-options [value='3']");
  await move("#last-score", 9);
  assert.match(await read("#tree-result"), /Rejected.*ID 3.*ID 7/);
  await click("#tree-options [value='2']");
  assert.match(await read("#tree-result"), /ID 7 wins/);
  await click("#arithmetic .turn-page a[href='#execution']");
  await click("#launch-options [value='1']");
  assert.match(await read("#launch-count"), /266/);
  assert.match(await read("#launch-effect"), /11\.69/);
  await click("#history-options [value='2']");
  assert.match(await read("#width-result"), /8\.77.*17\.71/);
  assert.match(await read("#advance-result"), /11\.26/);

  await visit("memory", "#capacity");
  await move("#positions", 4096);
  assert.equal(await read("#kv-size"), "48 MiB");
  await move("#positions", 33);
  assert.equal(await read("#kv-slack"), "31");
  await click("#mapping-options [value='1']");
  assert.match(await read("#address-result"), /33.*B.*block 0, offset 0/);
  await move("#address", 128);
  assert.match(await read("#address-result"), /128.*D.*block 1, offset 31/);
  assert.match(await read("#block-result"), /2\.807.*0\.987.*1\.010/);
  await click("#block-sizes [value='128']");
  assert.match(await read("#block-result"), /1\.352/);
  await click("#matching [value='4']");
  assert.equal(await read("#new-rows"), "4,728");
  await click("#memory .turn-page a[href='#scheduling']");
  await visible("#batch-replay");
  assert.equal(await read("#prefill-count"), "253 prefill");
  await click("#batch-next");
  assert.equal(await read("#prefill-count"), "253 prefill");
  await click("#batch-next");
  assert.equal(await read("#prefill-count"), "6 prefill");
  assert.equal(await read("#batch-lanes>div:nth-child(4)>span:last-child"), "1 / 32");
  await click("#batch-prev");
  assert.equal(await read("#batch-lanes>div:nth-child(4)>span:last-child"), "0 / 32");
  for (let n = 1; n <= 46; n++) {
    await move("#batch-step", n);
    assert.equal(await read("#batch-position"), n + " / 46");
    assert.ok(await page.locator("#batch-lanes .now").count() > 0);
  }
  assert.equal(await page.locator("#batch-lanes :is(.now,.past)").count(), 256);
  assert.match(await read("#batch-summary"), /128 of 128/);
  await click("#batch-replay [value='16']");
  assert.equal(await page.locator("#batch-lanes .now").count(), 8);
  await click("#reader-count [value='3']");
  assert.match(await read("#pool-result"), /41 blocks/);
  assert.equal(await page.locator("#streams i").count(), 128);
  await click("#stream-cap [value='16']");
  await click("#stream-window [value='200']");
  assert.match(await read("#stream-result"), /74\.0.*136\.3/);
  await click("#gap-matches [value='4']");
  assert.equal(await page.locator("#gap-plots i").count(), 90);
  assert.equal(await page.locator(".gap-plot:last-child .mixed").count(), 12);
  assert.match(await read("#percentile-table"), /12\.79.*55\.41/s);
  assert.match(await read("#gap-result"), /p95 goes up/);

  async function enginePage(tool) {
    await visible(`#reading #engine-ui .engine-nav [data-tool="${tool}"][aria-current="page"]`);
    assert.equal(await read(".mast nav [aria-current='page']"), "Engine");
    assert.equal(await read("#book h1:visible"), "Inside the engine");
    assert.equal(await page.locator("#book .colophon").isVisible(), true);
    assert.equal(await page.evaluate(() => scrollY), 0);
  }
  await click(".mast [href='#evidence']");
  await visible("#evidence");
  await click(".mast [href^='#view=token']");
  await enginePage("token");
  await page.goBack();
  await visible("#evidence");
  await page.goForward();
  await enginePage("token");
  await click(".engine-nav [data-tool='start']");
  await enginePage("start");
  await move("#reply-range", 1);
  await click("#next-reply-token");
  assert.equal(await page.inputValue("#reply-range"), "2");
  await click("[data-explain='2']");
  await click("#inspect-start-step");
  await visible("#guide [data-stage='2'][aria-current='step']");
  assert.match(page.url(), /component=selection/);
  await page.goBack();
  await visible("#start-view [data-explain='2'][aria-pressed='true']");
  assert.equal(await page.inputValue("#reply-range"), "2");
  await click("#start-serving");
  await enginePage("serving");
  await click("[data-action='next-step']");
  assert.match(page.url(), /chapter=serving.*step=1/);
  await visit("view=contract&plan=missing-input&scenario=tie", "#guide");
  await visible("[data-plan='missing-input'][aria-pressed='true']");
  await visit("view=faster&case=rejected", "#guide");
  await visible("[data-case='rejected'][aria-pressed='true']");
  await click(".mast nav [href='#essay']");
  await visible("#essay");
  await click(".mast [href^='#view=token']");
  await visible("#detail-view");
  assert.match(page.url(), /route=direct.*component=tokenizer.*chapter=conversation/);

  await click("#inspector [data-source] >> nth=0");
  await visible("#source-dialog");
  assert.match(await read("#source-location"), /Snapshot.*lines/);
  await page.keyboard.press("Escape");
  await page.setViewportSize({width:390,height:820});
  await click("#open-inspector");
  await visible("#inspector.mobile-open");
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("#inspector").isVisible(), false);

  await click(".mast [href='#evidence']");
  await visible("#evidence");
  await click(".mast [href^='#view=token']");
  await enginePage("token");
  const pages = await page.locator("[data-page]").evaluateAll(items => items.map(item => item.id));
  for (const width of [320, 390, 640, 768, 1024, 1360]) {
    await page.setViewportSize({width, height:800});
    await visit("view=token", "#engine-map");
    for (const tool of ["start", "serving", "faster", "contract", "token"]) {
      await click(`.engine-nav [data-tool="${tool}"]`);
      await enginePage(tool);
      const extent = await page.evaluate(() => document.documentElement.scrollWidth);
      assert.ok(extent <= width, `${tool} extends to ${extent}px at ${width}px`);
      if (tool !== "start" && width <= 1000) await visible("#open-inspector");
    }
    for (const id of pages) {
      await visit(id, "#" + id);
      const extent = await page.evaluate(() => document.documentElement.scrollWidth);
      assert.ok(extent <= width, `#${id} extends to ${extent}px at ${width}px`);
    }
  }
  assert.deepEqual(errors, []);
  const plain = await browser.newPage({javaScriptEnabled:false, offline:true});
  await plain.goto(pageURL);
  for (const id of pages) assert.ok(await plain.locator("#" + id).isVisible(), id);
  assert.equal(await plain.locator("#book button:visible").count(), 0);
  assert.equal(await plain.locator("#reply-a mark").textContent(), "third");
  console.log(`Checked ${pages.length} reading pages and five engine views at six widths, playback, evidence, engine links, history and script-free text.`);
}

(async () => {
  const browser = await chromium.launch({headless:true});
  try { await check(browser); }
  finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
