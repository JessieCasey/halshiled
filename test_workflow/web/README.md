# halshield web UI

React + TypeScript (Vite) frontend for `test_workflow/server.py`. UI text is Ukrainian.

```bash
# 1) the API on http://localhost:8000/api (the server serves no UI)
pip install -e ".[web]"
python test_workflow/server.py

# 2) the UI on http://localhost:5173 (Vite forwards /api to :8000)
cd test_workflow/web
npm ci
npm run dev

# optional static build into dist/ (not committed)
npm run build
```

| path | content |
|---|---|
| `src/tabs/Assistant.tsx` | «Асистент»: ask a question, both apps run side by side (streamed NDJSON from `POST /api/ask`, or a replay of `GET /api/saved`), steps, diffs, verdicts |
| `src/tabs/Flow.tsx`, `src/flow/` | «Як це працює»: animated agent graph with shields, the ClaimCheck funnel, PremiseCheck |
| `src/tabs/Results.tsx` | «Результати»: headline numbers, CI bar charts, C2 cascade, C3, categories, examples (`GET /api/results`) |
| `src/api.ts`, `src/types.ts` | API client and the shapes the server returns |
| `src/styles.css` | design tokens and all styles |

Fonts (Onest for text, Outfit for numbers) are bundled from `@fontsource`, so the UI also works offline.
