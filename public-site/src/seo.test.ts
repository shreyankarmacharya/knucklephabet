import { describe, expect, it } from "vitest";
import { ALL } from "./letters";
import { D } from "./data";
import { pageForPath, pageTitle, publicPages } from "./publicPages";
import { metadata, origin, renderPages, sitemap, structuredData } from "./seo";

describe("public addresses", () => {
  it("offers practice of that letter alone, in place, and a separate way into the alphabet", () => {
    for (const l of ALL) {
      const html = pageForPath(`/alphabet/${l}/`)?.render();
      expect(html).toContain(`href="#/letter/${l}">Practise ${l.toUpperCase()}</a>`);
      expect(html).toContain('Want the whole alphabet? <a href="/#/sign/0/0">Start learning</a>');
      expect(html).toContain((D.HANDSHAPES[l] || D.MOTION[l]).slice(1));
      expect(html).toContain(`alt="Hand signing the letter ${l.toUpperCase()} in American Sign Language (ASL)"`);
    }
  });

  it("uses the words people search with on each letter's page", () => {
    for (const l of ALL) {
      const L = l.toUpperCase();
      const page = pageForPath(`/alphabet/${l}/`);
      const moving = !!D.MOTION[l];
      const text = D.HANDSHAPES[l] || D.MOTION[l];
      const sentence = `${L} in American Sign Language (ASL): ${text[0].toLowerCase()}${text.slice(1)}`;
      expect(page?.title).toBe(`Letter ${L} in sign language (ASL): ${moving ? "how to draw it" : "try it on your webcam"}`);
      expect(page?.description).toBe(moving ? sentence : `${sentence} Check yours with your webcam, free.`);
      const html = page?.render();
      expect(html).toContain(`<h1 class="title">How to sign the letter ${L} in sign language (ASL)</h1>`);
      expect(html).toContain(`<p class="lead">${sentence}</p>`);
      expect(html?.includes("Use a laptop or desktop for camera practice")).toBe(!moving);
    }
  });

  it("shows each letter's tip on its page, and says the drawing is mirrored except for Z, which never flips", () => {
    for (const l of ALL) {
      const html = pageForPath(`/alphabet/${l}/`)?.render() ?? "";
      if (D.TIPS[l]) expect(html).toContain(`<p>${D.TIPS[l]}</p>`);
      expect(html.includes("Drawn like a mirror")).toBe(l !== "z");
    }
  });

  it("lists every look-alike for a letter, and leaves the section out when there is none", () => {
    for (const l of ALL) {
      const html = pageForPath(`/alphabet/${l}/`)?.render() ?? "";
      const misreads = Object.entries(D.MISREADS[l] || {});
      const pairs = D.CONTRASTS.filter((c) => c.letters.includes(l));
      expect(html.includes(`Easy to mix up with ${l.toUpperCase()}`)).toBe(misreads.length + pairs.length > 0);
      for (const [other, difference] of misreads) {
        expect(html).toContain(`<p>${difference}</p><a href="/alphabet/${other}/">See ${other.toUpperCase()}</a>`);
      }
      for (const { letters } of pairs) expect(html).toContain(`href="/compare/${letters}/"`);
    }
  });

  it("names the letters in each comparison's title and heading", () => {
    expect(pageForPath("/compare/gh/")?.title).toBe("G and H in ASL: how to tell them apart");
    expect(pageForPath("/compare/ast/")?.title).toBe("A, S and T in ASL: how to tell them apart");
    for (const { letters, difference } of D.CONTRASTS) {
      const page = pageForPath(`/compare/${letters}/`);
      expect(page?.render()).toContain(`<h1 class="title">${page?.title}</h1>`);
      expect(page?.description).toBe(`${difference} Compare the drawings side by side.`);
    }
  });

  it("links each authored comparison in both directions", () => {
    for (const { letters } of D.CONTRASTS) {
      const path = `/compare/${letters}/`;
      const html = pageForPath(path)?.render();
      expect(html).toContain(`href="/#/compare/${letters}/0"`);
      for (const l of letters) {
        expect(html).toContain(`href="/alphabet/${l}/"`);
        expect(pageForPath(`/alphabet/${l}/`)?.render()).toContain(`href="${path}"`);
      }
    }
  });

  it("keeps direct index files on their own page after JavaScript starts", () => {
    for (const page of publicPages) expect(pageForPath(page.path + "index.html")).toBe(page);
  });

  it("does not publish arbitrary words, personal routes or unknown combinations", () => {
    for (const path of ["/alphabet/aa/", "/compare/ab/", "/hi/anna/", "/me/", "/sign/name-anna/0/", "/test/1/", "/__proto__/"]) {
      expect(pageForPath(path)).toBeUndefined();
    }
  });

  it("has a single sitemap entry per public URL and dates only the revised pages anew", () => {
    const xml = sitemap();
    const urls = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((match) => match[1]);
    expect(urls).toEqual(publicPages.map(({ path }) => origin + path));
    expect(new Set(urls).size).toBe(4 + ALL.length + D.CONTRASTS.length);
    const dates = Object.fromEntries([...xml.matchAll(/<loc>([^<]+)<\/loc><lastmod>([^<]+)<\/lastmod>/g)].map((m) => [m[1], m[2]]));
    const redrawn = ["/alphabet/", ...[..."bcgijopq"].map((l) => `/alphabet/${l}/`)];
    for (const { path } of publicPages) {
      const expected = path === "/about/" || path === "/privacy/" ? "2026-12-18" : redrawn.includes(path) ? "2026-12-23" : "2026-12-22";
      expect(dates[origin + path]).toBe(expected);
    }
    expect(xml).not.toContain("#");
  });
});

describe("static HTML", () => {
  it("renders one matching head and body per route from the Vite template", () => {
    const pages = renderPages('<!-- page --><!-- end page --><div id="app"></div>');
    expect(pages).toHaveLength(publicPages.length);
    for (const { path, html } of pages) {
      expect(html.match(/<h1\b/g)).toHaveLength(1);
      expect(html).toContain(`<link rel="canonical" href="${origin}${path}">`);
      expect(html).toContain(`property="og:url" content="${origin}${path}"`);
      expect(html).toContain('name="twitter:title"');
      expect(html).not.toContain("Mockup controls");
    }
    expect(new Set(publicPages.map(pageTitle)).size).toBe(pages.length);
    expect(new Set(publicPages.map((p) => p.description)).size).toBe(pages.length);
    expect(pages[0].html).toContain('name="word" disabled');
    expect(() => renderPages("<html></html>")).toThrow();
  });

  it("gives each letter and the chart a picture of their own, and every page exactly one set of image tags", () => {
    const files = Object.keys(import.meta.glob("../public/**/*.{png,pdf}")).map((file) => file.replace("../public", ""));
    type Sized = [path: string, width: number, height: number];
    const own = new Map<string, Sized>([["/alphabet/", ["/images/asl-alphabet-chart.png", 1700, 2200]]]);
    for (const l of ALL) own.set(`/alphabet/${l}/`, [`/images/asl-letter-${l}.png`, 1200, 900]);
    for (const page of publicPages) {
      const [path, width, height] = own.get(page.path) ?? ["/og.png", 1200, 630];
      const head = metadata(page);
      for (const tag of ['property="og:image"', 'property="og:image:width"', 'property="og:image:height"', 'property="og:image:alt"', 'name="twitter:image"', 'name="robots"']) {
        expect(head.split(tag)).toHaveLength(2);
      }
      expect(files).toContain(path);
      expect(head).toContain(`property="og:image" content="${origin}${path}"`);
      expect(head).toContain(`name="twitter:image" content="${origin}${path}"`);
      expect(head).toContain(`property="og:image:width" content="${width}"`);
      expect(head).toContain(`property="og:image:height" content="${height}"`);
      expect(head).toContain('name="robots" content="max-image-preview:large"');
      const image = structuredData(page)["@graph"][0].primaryImageOfPage;
      if (own.has(page.path)) expect(image).toMatchObject({ "@type": "ImageObject", url: origin + path, width, height, caption: page.picture?.alt });
      else expect(image).toBeUndefined();
    }
    const chartPage = pageForPath("/alphabet/")?.render();
    expect(chartPage).toContain("Printable chart");
    expect(chartPage).toContain('<img src="/images/asl-alphabet-chart.png"');
    expect(chartPage).toContain('href="/images/asl-alphabet-chart.pdf"');
    expect(files).toContain("/images/asl-alphabet-chart.pdf");
  });

  it("escapes HTML and prevents an embedded end tag from closing the JSON script", () => {
    const description = '</script><b>"&';
    const head = metadata({ ...publicPages[0], description });
    expect(head.match(/<\/script>/g)).toHaveLength(1);
    expect(head).toContain("&lt;/script&gt;");
    expect(JSON.parse(head.split('ld+json">')[1].split("</script>")[0])["@graph"][0].description).toBe(description);
  });

  it("links site, application and author and supplies ordered breadcrumbs only for guides", () => {
    const graphs = publicPages.map(structuredData);
    const nodes = graphs.flatMap((data) => data["@graph"]);
    const byType = (type: string) => nodes.find((node) => node["@type"] === type);
    expect(byType("WebApplication")).toMatchObject({
      author: { "@id": byType("Person")?.["@id"] }, applicationCategory: "EducationalApplication", isAccessibleForFree: true,
    });
    expect(JSON.stringify(graphs)).not.toMatch(/aggregateRating|FAQPage|HowTo|"review"/);
    for (const page of publicPages) {
      const graph = structuredData(page)["@graph"];
      const url = origin + page.path;
      expect(graph[0]).toMatchObject({ url, isPartOf: { "@id": byType("WebSite")?.["@id"] } });
      const trail = graph.find((node) => node["@type"] === "BreadcrumbList");
      if (!page.letters) expect(trail).toBeUndefined();
      else expect(trail?.itemListElement).toMatchObject([
        { position: 1, item: { "@id": origin + "/" } }, { position: 2, item: { "@id": origin + "/alphabet/" } }, { position: 3, item: { "@id": url } },
      ]);
    }
  });
});
