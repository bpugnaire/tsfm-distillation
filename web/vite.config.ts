import { resolve } from "node:path";
import { defineConfig } from "vite";

const page = (f: string) => resolve(__dirname, f);
export default defineConfig({
  base: "./",
  build: {
    target: "es2022", // top-level await in the page scripts
    rollupOptions: {
      input: {
        home: page("index.html"),
        draw: page("draw.html"),
        results: page("results.html"),
        explore: page("explore.html"),
        race: page("race.html"),
        posts: page("posts.html"),
        // cards: page("cards.html"),  // hidden from the site 2026-12-08 (owner); sources kept
        evaluation: page("post-evaluation.html"),
        data: page("post-data.html"),
        student: page("post-student.html"),
        distillation: page("post-distillation.html"),
        compression: page("post-compression.html"),
        browser: page("post-browser.html"),
      },
    },
  },
});
