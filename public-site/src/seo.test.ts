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
