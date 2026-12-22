import { pageTitle, publicPages, type PublicPage } from "./publicPages";
import { esc, list } from "./view";

export const origin = "https://knucklephabet.vercel.app";
const site = { "@id": origin + "/#website" };
const app = { "@id": origin + "/#app" };
const author = { "@id": origin + "/about/#author" };
const github = "https://github.com/shreyankarmacharya";
const shareImage = {
  path: "/og.png", width: 1200, height: 630,
  alt: "The Knucklephabet logo, a fist signing the letter A on an orange tile, beside the name Knucklephabet and the line Learn the ASL alphabet with your own hands.",
};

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
    ...(page.picture && {
      primaryImageOfPage: {
        "@type": "ImageObject", url: origin + page.picture.path,
        width: page.picture.width, height: page.picture.height, caption: page.picture.alt,
      },
    }),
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
    graph.push({ "@type": "Person", ...author, name: "shreyankarmacharya", sameAs: github });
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
  const picture = page.picture ?? shareImage;
  const image = origin + picture.path;
  const alt = esc(picture.alt);
  const json = JSON.stringify(structuredData(page)).replaceAll("<", "\\u003c");
  return `<title>${title}</title>
<link rel="canonical" href="${url}">
<meta name="description" content="${description}">
<meta name="robots" content="max-image-preview:large">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${image}">
<meta property="og:image:width" content="${picture.width}">
<meta property="og:image:height" content="${picture.height}">
<meta property="og:image:alt" content="${alt}">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${image}">
<meta name="twitter:image:alt" content="${alt}">
<script type="application/ld+json">${json}</script>`;
}

// Change a page's date (publicPages.ts) only for a substantial revision to the published page.
export function sitemap() {
  const urls = publicPages.map(({ path, modified }) =>
    `  <url><loc>${origin}${path}</loc><lastmod>${modified}</lastmod></url>`);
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
    return { path: page.path, html };
  });
}
