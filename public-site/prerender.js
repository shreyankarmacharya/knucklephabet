import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { createServer } from "vite";

const server = await createServer({
  mode: "production",
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
try {
  const { renderPages, sitemap } = await server.ssrLoadModule("/src/seo.ts");
  const { ALL } = await server.ssrLoadModule("/src/letters.ts");
  await mkdir("dist/hands", { recursive: true });
  for (const l of ALL) {
    await copyFile(`src/assets/hands/${l.toUpperCase()}.svg`, `dist/hands/asl-${l}.svg`);
  }
  const template = await readFile("dist/index.html", "utf8");
  const pages = renderPages(template);
  for (const { path, html } of pages) {
    await mkdir("dist" + path, { recursive: true });
    await writeFile("dist" + path + "index.html", html);
  }
  await writeFile("dist/sitemap.xml", sitemap());
  console.log(`Rendered ${pages.length} public pages and sitemap.xml`);
} finally {
  await server.close();
}
