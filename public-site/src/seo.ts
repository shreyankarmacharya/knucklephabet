import { pageTitle, publicPages, type PublicPage } from "./publicPages";
import { esc, list } from "./view";

export const origin = "https://knucklephabet.vercel.app";
const site = { "@id": origin + "/#website" };
const app = { "@id": origin + "/#app" };
const author = { "@id": origin + "/about/#author" };
const github = "https://github.com/shreyankarmacharya";

export function structuredData(page: PublicPage) {
  const url = origin + page.path;
  const learning = page.letters || page.path === "/alphabet/";
  const graph: Record<string, unknown>[] = [{
    "@type": learning ? ["WebPage", "LearningResource"] : "WebPage",
    "@id": url,
    url, name: page.title, description: page.description, inLanguage: "en", isPartOf: site,
    ...(learning && { learningResourceType: page.letters ? "Lesson" : "Alphabet chart", educationalLevel: "Beginner" }),
    ...(page.path === "/" && { mainEntity: app }),
    ...(page.path === "/about/" && { author, about: app }),
    ...(page.letters && { breadcrumb: { "@id": url + "#breadcrumb" } }),
  }];
  if (page.path === "/") {
    graph.push(
      { "@type": "WebSite", ...site, name: "Knucklephabet", url, inLanguage: "en" },
      {
        "@type": "WebApplication", ...app, name: "Knucklephabet", url, description: page.description,
        applicationCategory: "EducationalApplication", isAccessibleForFree: true,
        browserRequirements: "JavaScript and a laptop or desktop webcam for camera practice",
        sameAs: github + "/knucklephabet", author,
      },
    );
  }
  if (page.path === "/about/") {
    graph.push({ "@type": "Person", ...author, name: "Shreyan Karmacharya", sameAs: github });
  }
  if (page.letters) {
    graph.push({
      "@type": "BreadcrumbList", "@id": url + "#breadcrumb",
      itemListElement: [
        { "@type": "ListItem", position: 1, name: "Home", item: { "@id": origin + "/" } },
        { "@type": "ListItem", position: 2, name: "ASL alphabet", item: { "@id": origin + "/alphabet/" } },
        { "@type": "ListItem", position: 3, name: list(page.letters), item: { "@id": url } },
      ],
    });
  }
  return { "@context": "https://schema.org", "@graph": graph };
}

export function metadata(page: PublicPage) {
  const title = esc(pageTitle(page));
  const description = esc(page.description);
  const url = origin + page.path;
  const json = JSON.stringify(structuredData(page)).replaceAll("<", "\\u003c");
  return `<title>${title}</title>
<link rel="canonical" href="${url}">
<meta name="description" content="${description}">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${origin}/og.png">
<script type="application/ld+json">${json}</script>`;
}

// Change a date only for a substantial revision to the published page.
export function sitemap() {
  const urls = publicPages.map(({ path }) =>
    `  <url><loc>${origin}${path}</loc><lastmod>2026-12-18</lastmod></url>`);
  return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.join("\n")}
</urlset>\n`;
}

export function renderPages(template: string) {
  const head = /<!-- page -->[\s\S]*?<!-- end page -->/;
  const root = '<div id="app"></div>';
  if (!head.test(template) || !template.includes(root)) throw new Error("Missing page slots in index.html");
  return publicPages.map((page) => {
    if (page.prepare && !page.prepare()) throw new Error("Unexpected redirect on " + page.path);
    let html = template.replace(head, () => metadata(page)).replace(root, () => `<div id="app">${page.render()}</div>`);
    if (page.path === "/") html = html.replace('aria-label="Privacy" hidden', 'aria-label="Privacy"');
    return { path: page.path, html };
  });
}
