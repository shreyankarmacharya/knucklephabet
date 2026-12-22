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
      expect(html).toContain(D.HANDSHAPES[l] || D.MOTION[l]);
      expect(html).toContain(`alt="ASL letter ${l.toUpperCase()}"`);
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

  it("has a single sitemap entry per public URL and a stable revision date", () => {
    const xml = sitemap();
    const urls = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((match) => match[1]);
    expect(urls).toEqual(publicPages.map(({ path }) => origin + path));
    expect(new Set(urls).size).toBe(4 + ALL.length + D.CONTRASTS.length);
    expect(xml.match(/<lastmod>\d{4}-\d\d-\d\d<\/lastmod>/g)).toHaveLength(urls.length);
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
