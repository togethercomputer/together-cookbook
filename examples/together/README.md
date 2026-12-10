# Together AI: publish each served model's facts in its models listing

- Upstream surface: Together inference docs https://docs.together.ai
  (OpenAI-compatible API at api.together.ai/v1; model catalog pages publish
  per-model context windows); cookbook `togethercomputer/together-cookbook`.
- Deliverables: `client/check.ts` (reference client, bun/node) and `server/`
  (a listing item whose `describedby` carries a model-layer facts document in
  the published shape, contract H4; fixture follows the docs' own
  `MiniMaxAI/MiniMax-M3.1-Flash` call example and 1M context).
- Integration point (host side): the models listing response — one descriptor
  per item from the route's own facts (H1-H5), so clients learn the window the
  deployment actually serves; client precedence is C4.
- Verification: `bun client/check.ts server/listing.json MiniMaxAI/MiniMax-M3.1-Flash`
  prints `{"model":"MiniMaxAI/MiniMax-M3.1-Flash","layer":"model","context":1000000,"output":8192}`
  with digest and size verified.
