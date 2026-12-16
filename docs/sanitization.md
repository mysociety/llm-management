# Sanitization and local resources

Both FOI pipelines run Presidio locally on CPU before model inference. The request
pipeline uses sanitized text for both CPU and Exoscale QuestionSlice and for Granite
classification, while API extraction results retain the original request text.
The response pipeline sanitizes request context, question text, additional text,
source bodies, and filenames together; question/source IDs and structural metadata
are preserved. The attested canonical input is passed to the configured remote
status model after the trained prompt has passed its token-budget check.

The initial policy replaces person names, email addresses, phone numbers, credit
card/IBAN identifiers, UK NHS/National Insurance numbers, and obvious numbered UK
street addresses. It preserves ordinary dates, organisations, and geographic names.
Addresses use a conservative custom pattern; detection is best effort and does not
cover every possible personal identifier or address format. Replacements such as
`<PERSON_1>` are consistent for matching detected values within one analysis. Existing
placeholders are preserved; replacement maps are discarded after each operation.
A sanitizer failure returns 503 and blocks inference.

`poetry install` installs Presidio and the pinned English spaCy model. Presidio loads
that installed model explicitly on CPU and never downloads a model during a request.
An alternative `spacy_model` in the local Presidio deployment must be installed before starting the service.

Model resources share the same model-family/version name across runtimes:
`question_slice` identifies the remote GPU deployment, `question_slice_cpu`
the full local CPU model, and `question_slice_head_cpu` its local classification
head used with GPU embeddings. Use these names in warm-up calls and groups.

Local resources load on demand. Use `POST /deployments/presidio/warm-up`,
`POST /deployments/question_slice_cpu/warm-up`,
`POST /deployments/question_slice_head_cpu/warm-up`, or
`POST /deployments/question_extractor_tokenizer/warm-up` to warm them explicitly. These endpoints
use the same authentication as the rest of the API. The shared
`POST /deployments/{slug}/warm-up` endpoint accepts both remote deployments and registered local resource
names; local success returns `action: "warmed"` and `replicas: null`. `GET /local-deployments` reports resource
controllers constructed in the current worker. Local resource names can also be
included alongside remote deployment slugs in deployment groups. Individual and
group `cool-down` actions shorten local idle expiry to at most 60 seconds;
`scale-to-zero` unloads local resources immediately. Busy resources are protected.
New work or warm-up cancels a shortened idle deadline.

Idle cleanup drops model/tokenizer references after `CPU_IDLE_TIMEOUT_MINUTES`
(default 15), and the next request reloads them from the persistent model cache.
Active work is protected even when its HTTP caller disconnects. This is in-process
unloading: Python/native allocators may retain memory. Multiple API workers each own
their resources and idle timers, so warm-up reaches the worker handling that call.

FOI and WTT inference adapters require a locally created `Sanitized[T]` wrapper
and reject raw inputs at runtime. The wrapper stores an immutable JSON snapshot
and returns a fresh typed copy on each access. FOI topic classification sanitizes
the chat payload after construction.
Future GPU adapters should require this contract and unwrap only at the transport
boundary. Raw proxy and other agent endpoints retain their existing contracts.

Email validation uses the public-suffix snapshot bundled with `tldextract`. It does
not download suffix lists or write a suffix cache during sanitization.

## WriteToThem safe summary

The English pipeline masks UK addresses, postcodes, email addresses, phone numbers
and case references before Presidio to avoid partial address matches. It checks
for contact-only descriptions before and after recognition. The local sanitizer
normalizes numbered placeholders to `<ANONYMIZED>`. Only attested text can enter
the model request. Neither raw text nor a caller-supplied attestation is accepted
by the inference adapter.

`POST /endpoint/wtt/safe_summary` accepts 1 to 20,000 characters.
The tokenizer's `max_tokens` setting
limits the full chat prompt. The default cutoff of 1,536 leaves 512 tokens
for generation in the 2,048-token context. Longer prompts go to review
without truncation. One constrained chat completion selects
`keep`, `edit` or `summary`. Edits must preserve existing masks, punctuation and
words outside the replaced spans. Summaries must shorten the input without
introducing new numbers. The resolver rejects unexpected placeholders, known
identifier patterns and empty subjects. These checks cannot establish that a
summary preserves the writer's meaning or removes every identifying clue.

### Deployment checks

Use a read-only `HF_TOKEN` for the private release, separate from the credentials
used to invoke the deployment. The tokenizer uses the pinned revision in
`conf/deployments.toml`. Exoscale managed imports by repository name, so verify
the imported artifact separately before rollout. The configured revision header
reports the catalog pin. It cannot certify the remote weights.

The trained prompt and JSON schema live in
[`wtt/contract`](../src/llm_management/wtt/contract/). Their hashes are checked
in the local validation tests. Review changes to those assets against the
training release before updating the expected hashes.

Run the offline checks with
`script/test tests/test_wtt.py tests/test_wtt_validation.py`.
The following opt-in checks require access to the private synthetic validation split and
provision a paid deployment in the isolated external test environment.

```bash
script/test --all -m external tests/test_wtt_external.py -v
```

The replay checks the packaged prompt and passes the reference answers through
the parser and resolver. This catches validation changes that reject previously
valid examples. Only the two live tests provision a GPU. They exercise the
endpoint with synthetic descriptions and probe enforcement of the root `anyOf` grammar.
Confirm the provider supports `GraniteMoeHybridForCausalLM` and the strict
schema before sending operational descriptions. Keep constrained decoding
enabled. Sample accepted and held descriptions in a restricted environment
for residual identifiers, stance, tone and changes in topic before wider use.
