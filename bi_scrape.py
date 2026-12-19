!pip -q install playwright
!playwright install chromium
!playwright install-deps chromium
%%writefile bi_scrape.py
import json, re, time, os
from playwright.sync_api import sync_playwright

URL = "https://www.bi.go.id/id/statistik/indikator/bi-rate.aspx"
HEADLESS = True
FETCH_BODY = True
INCREMENTAL = True          # False kalo mau scrape ulang semua halaman
STOP_AFTER_NO_NEW_PAGES = 1 # stop setelah N halaman penuh tanpa data baru
RETRY_MISSING_BODY = True   # sekalian coba ulang baris lama yang teks-nya kosong
MAX_PAGES = 200
LINKS_OUT = "bi_rate_links.json"
OUT = "bi_rate_pressrelease.json"

BULAN = {"Januari":1,"Februari":2,"Maret":3,"April":4,"Mei":5,"Juni":6,"Juli":7,
         "Agustus":8,"September":9,"Oktober":10,"November":11,"Desember":12}

def parse_tanggal(s):
    d, b, y = s.split()
    return f"{int(y):04d}-{BULAN[b]:02d}-{int(d):02d}"

def parse_rate(s):
    return float(s.replace("%", "").replace(",", ".").strip())

def load_json(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, list) else []
    except Exception:
        return []

def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ---------------- tabel ----------------
def read_rows(page):
    raw = page.evaluate(r"""() => [...document.querySelectorAll('table tr')].map(tr => {
        const tds = [...tr.querySelectorAll('td')].map(td => td.innerText.trim());
        const a = tr.querySelector('td:last-child a[href]');
        return {tds, href: a ? a.href : null};
    }).filter(r => r.tds.length >= 4)""")
    rows = []
    for r in raw:
        try:
            rows.append({"no": int(r["tds"][0]),
                         "tanggal": parse_tanggal(r["tds"][1]),
                         "bi_rate": parse_rate(r["tds"][2]),
                         "url": r["href"]})
        except Exception:
            continue
    return rows

def sig_of(page):
    return tuple((r["tanggal"], r["url"]) for r in read_rows(page))

def wait_loaded(page, before, timeout=8000):
    """tunggu sampai tabel berubah, nggak kosong, dan stabil."""
    end = time.time() + timeout / 1000
    while time.time() < end:
        page.wait_for_timeout(300)
        s = sig_of(page)
        if s and s != before:
            page.wait_for_timeout(700)
            if sig_of(page) == s:
                return s
    return None

# ---------------- pager ----------------
SCAN_JS = r"""() => {
  document.querySelectorAll('[data-pg]').forEach(e => e.removeAttribute('data-pg'));
  const table = document.querySelector('table');
  const tb = table ? table.getBoundingClientRect().bottom + window.scrollY : 0;
  const top = e => e.getBoundingClientRect().top + window.scrollY;
  const txt = e => (e.innerText || '').trim();
  const isFixed = e => { for (let p = e; p && p !== document.body; p = p.parentElement) {
      const s = getComputedStyle(p).position; if (s === 'fixed' || s === 'sticky') return true; } return false; };
  const cand = [...document.querySelectorAll('a,button,li,span,div')].filter(e => {
    const r = e.getBoundingClientRect();
    if (r.width < 15 || r.height < 15 || r.width > 120 || r.height > 120) return false;
    if (top(e) < tb - 5 || isFixed(e)) return false;
    const t = txt(e);
    const cls = String(e.className || '');
    const isNum = /^\d{1,4}$/.test(t) || t === '...' || t === '…';
    const isIcon = t === '' && (e.querySelector('svg,i,img') || /chevron|arrow|angle|next|prev/i.test(cls));
    return isNum || isIcon;
  });
  const nums = cand.filter(e => /^\d{1,4}$/.test(txt(e)));
  const groups = {};
  nums.forEach(e => { const k = Math.round(top(e) / 15); (groups[k] = groups[k] || []).push(e); });
  let best = null;
  for (const k in groups) if (!best || groups[k].length > best.length) best = groups[k];
  if (!best || best.length < 2) return [];
  const rowTop = top(best[0]);
  let items = cand.filter(e => Math.abs(top(e) - rowTop) <= 25);
  items = items.filter(e => !items.some(o => o !== e && e.contains(o)));
  items.sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left);

  const lefts = e => e.getBoundingClientRect().left;
  const numItems = items.filter(e => /^\d{1,4}$/.test(txt(e)));
  const minNumLeft = Math.min(...numItems.map(lefts));
  const maxNumLeft = Math.max(...numItems.map(lefts));
  const bgOf = e => { for (const x of [e, e.parentElement]) { if (!x) continue;
      const c = getComputedStyle(x).backgroundColor; if (c && c !== 'rgba(0, 0, 0, 0)' && c !== 'transparent') return c; } return 'none'; };
  const clsOf = e => String(e.className || '') + ' ' + String((e.parentElement && e.parentElement.className) || '');
  const bgCount = {}; numItems.forEach(e => { const b = bgOf(e); bgCount[b] = (bgCount[b] || 0) + 1; });

  return items.map((e, i) => {
    e.setAttribute('data-pg', i);
    const t = txt(e);
    const kind = /^\d{1,4}$/.test(t) ? 'num' : (t === '' ? 'icon' : 'dots');
    let side = null;
    if (kind === 'icon') side = lefts(e) < minNumLeft ? 'prev' : 'next';
    if (kind === 'dots') side = lefts(e) > maxNumLeft ? 'kanan' : (lefts(e) < minNumLeft ? 'kiri' : 'tengah');
    let active = false;
    if (kind === 'num') {
      active = /active|current|selected/i.test(clsOf(e)) ||
               e.getAttribute('aria-current') === 'page' ||
               (e.parentElement && e.parentElement.getAttribute('aria-current') === 'page');
      if (!active && numItems.length > 2 && bgCount[bgOf(e)] === 1 && bgOf(e) !== 'none') active = true;
    }
    return {i, text: t, kind, side, active};
  });
}"""

def scan_pager(page):
    try:
        return page.evaluate(SCAN_JS)
    except Exception:
        return []

def click_pg(page, idx):
    loc = page.locator(f'[data-pg="{idx}"]').first
    try:
        loc.scroll_into_view_if_needed(timeout=2000)
        loc.click(timeout=3000)
        return True
    except Exception:
        try:
            loc.click(timeout=3000, force=True)
            return True
        except Exception:
            return False

def cur_page_number(items, fallback):
    for it in items:
        if it["kind"] == "num" and it["active"]:
            return int(it["text"])
    return fallback

def dump_pager(page, name="pager_debug.html"):
    try:
        html = page.evaluate(r"""() => { const e = document.querySelector('[data-pg]');
            if (!e) return 'pager tidak ditemukan'; let p = e;
            for (let i = 0; i < 3 && p.parentElement; i++) p = p.parentElement;
            return p.outerHTML.slice(0, 20000); }""")
    except Exception as ex:
        html = f"error: {ex}"
    with open(name, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML pager disimpan ke {name}")

def try_strategy(name, items, curn):
    nums = [it for it in items if it["kind"] == "num"]
    if name == "angka_berikut":
        for it in nums:
            if int(it["text"]) == curn + 1:
                return it["i"]
    elif name == "panah_next":
        for it in items:
            if it["kind"] == "icon" and it["side"] == "next":
                return it["i"]
    elif name == "dots_kanan":
        for it in items:
            if it["kind"] == "dots" and it["side"] == "kanan":
                return it["i"]
    elif name == "dots_tengah":
        for it in items:
            if it["kind"] == "dots" and it["side"] == "tengah":
                return it["i"]
    elif name == "lompat_terbesar":
        bigger = [it for it in nums if int(it["text"]) > curn]
        if bigger:
            return max(bigger, key=lambda it: int(it["text"]))["i"]
    return None

STRATEGIES = ["angka_berikut", "panah_next", "dots_kanan", "dots_tengah", "lompat_terbesar"]

def go_next(page, cur, seen_session, scraped_rows, existing_keys):
    for name in STRATEGIES:
        items = scan_pager(page)
        if not items:
            continue
        curn = cur_page_number(items, cur)
        idx = try_strategy(name, items, curn)
        if idx is None:
            continue
        before = sig_of(page)
        if not click_pg(page, idx):
            continue
        is_dots = name.startswith("dots")
        s = wait_loaded(page, before, timeout=3000 if is_dots else 8000)

        if is_dots and s is None:
            page.wait_for_timeout(500)
            items = scan_pager(page)
            curn = cur_page_number(items, cur)
            idx2 = try_strategy("angka_berikut", items, curn) or try_strategy("lompat_terbesar", items, curn)
            if idx2 is not None and click_pg(page, idx2):
                s = wait_loaded(page, before, timeout=8000)

        if s is None:
            continue

        new_sess = 0
        new_file = 0
        for r in read_rows(page):
            key = (r["tanggal"], r.get("url"))
            if key not in seen_session:
                seen_session.add(key)
                scraped_rows.append(r)
                new_sess += 1
                if key not in existing_keys:
                    new_file += 1
        print(f"   via '{name}' -> +{new_sess} baris (baru: {new_file}) | {s[0][0]} .. {s[-1][0]}")
        if new_sess > 0:
            return True, new_file
    return False, 0

# ---------------- isi siaran pers ----------------
def clean_body(text):
    text = re.sub(r"[\u200b\xa0]+", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    meta = {}
    m = re.search(r"\n([^\n]*\d{1,2}/\d{1,2}/\d{4}[^\n]*)\nHits:\s*\d+\s*\n+([^\n]+)", text)
    if m:
        meta["terbit"] = m.group(1).strip()
        meta["judul"] = m.group(2).strip()
        text = text[m.start():].strip()
    else:
        rib = re.search(r"Skip Ribbon Commands\s*", text)
        if rib:
            text = text[rib.end():].strip()
    cut = re.search(r"\n(Contact Center Bank Indonesia Bicara|Halaman ini terakhir diperbarui)", text)
    if cut:
        text = text[:cut.start()].strip()
    nomor = re.search(r"No\.?:?\s*(\d+/\d+/DKom)", text)
    meta["nomor"] = nomor.group(1) if nomor else None
    meta["teks"] = text
    return meta

def fetch_body(ctx, url):
    p = ctx.new_page()
    try:
        p.goto(url, wait_until="domcontentloaded", timeout=45000)
        p.wait_for_timeout(1000)
        title = p.title()
        raw = p.evaluate(r"""() => { document.querySelectorAll('script,style,nav,footer,header').forEach(e => e.remove());
                                   return document.body.innerText; }""")
        d = clean_body(raw)
        d["judul_halaman"] = title
        return d
    except Exception as e:
        return {"error": str(e)}
    finally:
        p.close()

# ---------------- main ----------------
def main():
    existing_links = load_json(LINKS_OUT)
    existing_out = load_json(OUT)

    existing_map = {}
    for r in existing_links:
        if r.get("tanggal"):
            existing_map[(r["tanggal"], r.get("url"))] = dict(r)
    for r in existing_out:
        if r.get("tanggal"):
            key = (r["tanggal"], r.get("url"))
            merged = dict(existing_map.get(key, {}))
            merged.update(r)
            existing_map[key] = merged

    existing_keys = set(existing_map.keys())
    existing_out_keys = {(r["tanggal"], r.get("url")) for r in existing_out if r.get("tanggal")}
    print(f"data lama terdeteksi: {len(existing_keys)} baris")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=HEADLESS, args=["--no-sandbox"])
        ctx = browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                                  viewport={"width": 1400, "height": 1000})
        page = ctx.new_page()
        page.goto(URL, wait_until="networkidle", timeout=60000)
        page.wait_for_selector("table tr td", timeout=30000)

        seen_session, scraped_rows = set(), []
        first_rows = read_rows(page)
        new_vs_file = 0
        for r in first_rows:
            key = (r["tanggal"], r.get("url"))
            if key not in seen_session:
                seen_session.add(key)
                scraped_rows.append(r)
                if key not in existing_keys:
                    new_vs_file += 1
        print(f"halaman 1: {len(first_rows)} baris | baru: {new_vs_file}")

        no_new_streak = 1 if (INCREMENTAL and existing_keys and first_rows and new_vs_file == 0) else 0
        cur = 1
        while cur < MAX_PAGES:
            if INCREMENTAL and existing_keys and no_new_streak >= STOP_AFTER_NO_NEW_PAGES:
                print(f"udah {no_new_streak} halaman penuh tanpa baris baru -> stop")
                break
            moved, new_file = go_next(page, cur, seen_session, scraped_rows, existing_keys)
            if not moved:
                print("nggak bisa lanjut / nggak ada data baru -> selesai")
                dump_pager(page)
                break
            cur += 1
            print(f"halaman {cur}: total ter-scan {len(scraped_rows)} | baru di halaman ini: {new_file}")
            if INCREMENTAL and existing_keys:
                no_new_streak = no_new_streak + 1 if new_file == 0 else 0

        # gabung data baru ke data lama (nggak nimpa teks yang udah ada)
        total_baru = 0
        for r in scraped_rows:
            key = (r["tanggal"], r.get("url"))
            if key in existing_map:
                old = dict(existing_map[key])
                old["bi_rate"] = r["bi_rate"]
                existing_map[key] = old
            else:
                existing_map[key] = dict(r)
                total_baru += 1

        data = list(existing_map.values())
        data.sort(key=lambda x: (x["tanggal"], x.get("url") or ""), reverse=True)
        for idx, r in enumerate(data, 1):
            r["no"] = idx

        if total_baru > 0 or not os.path.exists(LINKS_OUT):
            links_only = [{k: r.get(k) for k in ("no", "tanggal", "bi_rate", "url")} for r in data]
            save_json(LINKS_OUT, links_only)
            print(f"{len(links_only)} baris tersimpan di {LINKS_OUT} (baru: {total_baru} | terlama: {data[-1]['tanggal']})")
        else:
            print(f"nggak ada link baru -> {LINKS_OUT} nggak diubah (total: {len(data)})")

        if FETCH_BODY:
            if RETRY_MISSING_BODY:
                targets = [r for r in data if r.get("url") and not r.get("teks")]
            else:
                targets = [r for r in data if r.get("url") and (r["tanggal"], r.get("url")) not in existing_out_keys]

            print(f"siaran pers perlu di-fetch: {len(targets)}")
            fetched = 0
            for i, r in enumerate(targets, 1):
                res = fetch_body(ctx, r["url"])
                if res.get("teks"):
                    r.pop("error", None)
                    fetched += 1
                r.update(res)
                print(f"[{i}/{len(targets)}] {r['tanggal']} {'ok' if r.get('teks') else 'GAGAL'}")
                time.sleep(1)
                if i % 10 == 0:
                    save_json(OUT, data)

            if total_baru > 0 or fetched > 0 or not os.path.exists(OUT):
                save_json(OUT, data)
                print(f"tersimpan: {OUT} ({len(data)} rekaman | baru: {total_baru} | body ter-fetch: {fetched})")
            else:
                print(f"nggak ada update baru -> {OUT} nggak diubah (total: {len(data)})")

        browser.close()

if __name__ == "__main__":
    main()
