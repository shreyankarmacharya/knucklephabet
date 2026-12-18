import { defineConfig } from "vitest/config";

/* The page may only talk to its own server. The hand tracker library tries to send usage logs to Google when it stops,
   and the setup screen promises nothing leaves the device, so the browser is told to refuse anything else.
   The development server also needs its own socket for live reload. */
const onlyOwnServer = {
  name: "only-own-server",
  transformIndexHtml(html, context) {
    const connect = ["'self'", "blob:", "data:", ...(context.server ? ["ws://localhost:*", "ws://127.0.0.1:*"] : [])].join(" ");
    return html.replace("<head>", `<head>\n<meta http-equiv="Content-Security-Policy" content="connect-src ${connect}">`);
  },
};

/* "test" mode builds into dist-test with the hooks the rig needs. "testing" is the owner's private build with the test controls and a real camera.
   "friends" is the public site plus a welcome for the friends who test it, deployed only to the friend-test address. */
export default defineConfig(({ mode }) => ({
  plugins: [onlyOwnServer],
  appType: mode === "production" ? "mpa" : "spa",
  // light-dark() needs these versions. Older targets make the build rewrite it into an OS-setting toggle, which breaks the theme override.
  build: { outDir: mode === "test" ? "dist-test" : mode === "testing" ? "dist-testing" : mode === "friends" ? "dist-friends" : "dist", cssTarget: ["chrome123", "firefox120", "safari17.5"] },
}));
