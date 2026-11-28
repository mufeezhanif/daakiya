# Daakiya (ڈاکیا)

**Offline courier booking from messy WhatsApp orders.** A fine-tuned Qwen3-1.7B reads a Pakistani cash-on-delivery order written the way customers actually type it (English, Roman Urdu or a mix) and returns a courier-ready booking: receiver, phone, city, area, address, landmark, items, COD amount, payment type, and the details the seller still has to ask for. It runs on a CPU. No GPU and no cloud AI API.

Built for the [Qwen Local Hackathon 2026](https://luma.com/zymwkh7c) by Qwen Pakistan.

[CPU-only live demo (free Colab)](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/demo/daakiya_cpu_demo.ipynb) · [GGUF model](https://huggingface.co/someone786/daakiya-qwen3-1.7b-GGUF) · [LoRA adapter and evidence](https://huggingface.co/someone786/daakiya-qwen3-1.7b-lora) · [Training notebook](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/train/daakiya_colab.ipynb)

## The problem

Small online sellers in Pakistan take most orders in chat: Instagram DMs, WhatsApp and Facebook. Payment is usually cash on delivery. Every order then has to be typed into a courier portal by hand, and customer messages look like this:

> pindi, chaklala scheme 3, house 102 street 7, naam Fatima, number +923114455667, 1 school bag, dhai hazar

The seller has to know that *pindi* is Rawalpindi, that *+923114455667* must become *03114455667*, and that *dhai hazar* is Rs 2,500. They also have to notice what is missing or ambiguous. *DHA Phase 2* exists in Lahore, Karachi and Islamabad, so the parcel cannot be booked until the customer says which city. A bad booking means a failed delivery and a return shipment the seller pays for.

## What Daakiya returns

This is a real held-out example from the hand-written test set. Both models got the same prompt and greedy decoding.

> bhai DHA phase 2 mein bhejna hai, house 40 lane 3, number 03458876543, naam Hamza. 2 perfume 100ml, total 5000

**Base Qwen3-1.7B** guesses a city and asks for an address it already has:

```json
{"customer_name": "Hamza", "phone": "03458876543", "city": "Islamabad", "area": "DHA Phase 2", "address": "House 40, Lane 3",
 "landmark": null, "items": [{"name": "perfume", "qty": 2}], "cod_amount": 5000, "payment": "cod", "missing": ["city", "address"]}
```

**Daakiya** sees that DHA Phase 2 exists in Lahore, Karachi and Islamabad, so it doesn't guess. It flags only the city:

```json
{"customer_name": "Hamza", "phone": "03458876543", "city": null, "area": "DHA Phase 2", "address": "House 40, Lane 3",
 "landmark": null, "items": [{"name": "perfume 100ml", "qty": 2}], "cod_amount": 5000, "payment": "cod", "missing": ["city"]}
```

The demo app then drafts the reply: *"Assalam o alaikum Hamza! … DHA Phase 2 kis city mein hai?"*

It also handles these cases:
- Phone formats such as `+92 300 …`, `92300…` and `0300 123 4567`. Invalid or landline numbers are rejected.
- Corrections sent later in the chat ("sorry number ghalat tha, sahi …").
- Amounts like 4.5k, 4,500/-, *saadhe teen hazar*, *char hazar do sau*.
- Delivery charges, which are added to the total, and partial advances, which are subtracted.
- Fully prepaid orders (Easypaisa, JazzCash, bank transfer).
- Cities inferred from sectors like G-9/2, and refused for ambiguous areas.
- Recipients who are not the sender.

The demo app turns the `missing` list into a Roman Urdu reply that asks the customer for exactly those details. It exports confirmed bookings as CSV for courier bulk upload.

## Results

<!-- RESULTS:START -->
Same system prompt, same held-out orders, greedy decoding. The base is the 4-bit Qwen3-1.7B with the adapter disabled, and the fine-tuned model is the same base with the adapter (before GGUF export).

| Test set | Booking-ready (all courier fields exact) | Mean field accuracy | Valid JSON |
| --- | --- | --- | --- |
| In-distribution (100) | 0.0% → **85.0%** | 47.8% → **97.7%** | 100.0% → 100.0% |
| Unseen cities and phrasing (80) | 0.0% → **35.0%** | 42.0% → **84.5%** | 100.0% → 100.0% |
| Hand-written messages (28) | 0.0% → **57.1%** | 62.9% → **91.8%** | 100.0% → 100.0% |

<details><summary>Per-field accuracy, base → fine-tuned</summary>

| Field | In-distribution (100) | Unseen cities and phrasing (80) | Hand-written messages (28) |
| --- | --- | --- | --- |
| `customer_name` | 94.0% → 100.0% | 85.0% → 91.2% | 89.3% → 96.4% |
| `phone` | 70.0% → 96.0% | 73.8% → 87.5% | 92.9% → 96.4% |
| `city` | 43.0% → 92.0% | 42.5% → 62.5% | 82.1% → 92.9% |
| `area` | 60.0% → 99.0% | 57.5% → 82.5% | 67.9% → 78.6% |
| `address` | 18.0% → 100.0% | 17.5% → 91.2% | 60.7% → 82.1% |
| `landmark` | 67.0% → 100.0% | 55.0% → 93.8% | 96.4% → 100.0% |
| `items` | 38.0% → 99.0% | 27.5% → 80.0% | 42.9% → 92.9% |
| `cod_amount` | 42.0% → 99.0% | 37.5% → 88.8% | 39.3% → 85.7% |
| `payment` | 46.0% → 100.0% | 23.8% → 88.8% | 57.1% → 96.4% |
| `missing` | 0.0% → 92.0% | 0.0% → 78.8% | 0.0% → 96.4% |

</details>

Training: 720 examples, 15.3 minutes on a free Colab Tesla T4, peak 4.81 GB GPU memory. [All outputs and settings](https://huggingface.co/someone786/daakiya-qwen3-1.7b-lora/tree/main/evidence).
<!-- RESULTS:END -->

**Booking-ready** means every field a courier needs is exactly right: receiver, phone, city, address, items, COD amount, payment type and the missing-fields list. One wrong digit or one wrong rupee counts as a failure.

### v2: more cities (decision rule fixed before the run finished)

v1 was wrong about the city in 30 of its 52 failed unseen-city orders. It had seen only nine cities, so it snapped new ones to a known city (Mardan became Multan) or read a multi-word city as a person ("Rahim Yar Khan" as the receiver). v2 retrains on [`data/train_v2.jsonl`](data/train_v2.jsonl), built by [`generate_v2.py`](data/generate_v2.py):
- v1's 720 orders, unchanged.
- 560 new orders from 85 other Pakistani cities and towns, multi-word names included (Dera Ghazi Khan, Toba Tek Singh, Mandi Bahauddin).
- 220 new orders from the v1 cities, with more delivery-charge and advance arithmetic.

v2 was designed after reading v1's unseen-city errors. The seven test cities, their areas and the test-only phrasings are still excluded from training. Every validation and test file is byte-identical to v1 (SHA-256 in [`data/manifest_v2.json`](data/manifest_v2.json)).

**Rule, committed before v2's results existed:** v2 replaces v1 only if both of these hold:
- Unseen-city booking-ready improves by at least 5 points.
- Neither the in-distribution set nor the hand-written set loses more than one order.

Otherwise v1 stays, and v2 is reported here as a negative result.

## How it was built

**Task and schema.** One system prompt ([system_prompt.txt](system_prompt.txt)) defines ten fields and the rules. Both the base and fine-tuned models get exactly this prompt in every comparison, so the base model gets a fair chance.

**Data** ([data/](data/)): every example is synthetic. No real customer data was used.
- [`generate.py`](data/generate.py) builds orders from a random specification and computes the label from that same specification, so labels are exact by construction.
- The generator varies:
  - nine training cities with aliases (lhr, khi, isb, pindi…)
  - real area names, including sector, phase and block conventions
  - nine areas that exist in several cities
  - ten phone formats
  - Roman Urdu number words
  - four message styles: chat, form, forwarded WhatsApp log with timestamps, and run-on
  - corrections, recipients who aren't the sender, prepaid, advance and delivery-charge cases
  - missing and invalid fields
- Splits:
  - 720 train, 60 validation and 100 in-distribution test orders.
  - 80 out-of-distribution test orders. These use seven cities never seen in training, unseen phrasings and an unseen run-on style.
  - 28 hand-written messages ([`handwritten.py`](data/handwritten.py)), each written and labelled by hand. They include cases the generator never produces: a rural Chak address, a landline number, an Urdu-script greeting, an all-caps message and a mother receiving her son's order.

**Training** ([train/daakiya_colab.ipynb](train/daakiya_colab.ipynb)) ran on a free Colab T4 with Unsloth:
- QLoRA on a 4-bit Qwen3-1.7B, r=16, alpha=32, all attention and MLP projections.
- 3 epochs, learning rate 2e-4, effective batch 8.
- Loss on the answer only, with thinking disabled in the chat template.
- The notebook records base answers first with the adapter disabled, then trains and re-asks the same held-out prompts with greedy decoding.

**Scoring** ([eval/score.py](eval/score.py)): the same code runs on the GPU and CPU runs.
- An answer counts only if it parses as JSON.
- Phone, payment and COD are compared exactly.
- Name and city ignore case.
- Area, address and landmark ignore punctuation and spacing.
- Items compare as a multiset, and missing as a set.

**Quantization:** after merging, the model is exported to GGUF Q4_K_M (about 1.1 GB) and Q8_0, and both are benchmarked on a CPU-only llama.cpp server.

## Run it

**Nothing to install:** open the [CPU demo notebook](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/demo/daakiya_cpu_demo.ipynb) on a free Colab **CPU** runtime (2 vCPU, no GPU) and use Run all. It benchmarks the GGUF files with llama.cpp, then opens the seller app. In the app, **Compare** shows the stock base model on the same order.

**On any laptop with Ollama:**

```bash
ollama run hf.co/someone786/daakiya-qwen3-1.7b-GGUF:Q4_K_M
```

For results identical to the evaluation, use the Modelfile, which pins the non-thinking template and the system prompt:

```bash
git clone https://github.com/mufeezhanif/daakiya && cd daakiya
# download daakiya-qwen3-1.7b-Q4_K_M.gguf from the GGUF repo into models/
ollama create daakiya -f models/Modelfile
ollama run daakiya "naam Hamza, house 40 lane 3 DHA phase 2, 03458876543, 2 perfume 100ml, total 5000"
```

**With llama.cpp:**

```bash
llama-server -m daakiya-qwen3-1.7b-Q4_K_M.gguf --port 8081 -c 2048 -ngl 0   # fine-tuned, CPU only
llama-server -m Qwen3-1.7B-Q4_K_M.gguf --port 8082 -c 2048 -ngl 0           # optional: stock base for Compare
python app/server.py                                                         # web app on http://127.0.0.1:8765
```

**Reproduce training:** open the notebook in Colab with a T4, add a Hugging Face write token as the secret `HF_TOKEN`, then use Run all.

## Limitations

- The training data is synthetic. The hand-written set tests realism, but it is 28 messages written by one team, not a field study. Real seller chats would be the next evaluation.
- Names are kept as written. Items are kept as written and not mapped to a seller's catalogue.
- City inference covers the areas in the generator. Cities never seen in training are the weakest point: city accuracy is 62.5% on the unseen-city test, against 92% in-distribution.
- These are real errors from the 12 hand-written messages that are not fully right:
  - Spoken money: *dhai hazar* became 2000 instead of 2500. *saadhe chaar hazar*, spelled "chaar" where the training data says "char", became 4400. *chay hazar* became 3000.
  - Advance payment: "1000 advance … total 4200 tha" was marked as fully prepaid.
  - Phone: `0092-321-…` was not normalized. That format appears only in the unseen-phrasing pool, never in training.
  - Receiver: "Main Kashif bol raha hoon, parcel meri ammi Shamim Akhtar ke naam pe" picked the sender as the receiver.
  - City: a sector written first in the message ("F-10/3 house 12…") was returned as the city.
  - Rural address: Chak and Tehsil were mapped to the district instead of the town.
  - Block placement: three misses only put the block in `area` instead of `address`. For a courier that is harmless, but the strict score counts it.
- These failures shaped the next data round: more spoken-money forms and spellings, advance phrasings, and recipients who differ from the sender.
- Urdu script beyond greetings is not covered.
- Prices are copied, not looked up. If the customer never states an amount, Daakiya asks instead of guessing.

## Credits

[Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0) · [Unsloth](https://github.com/unslothai/unsloth) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · training recipe adapted from [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) (MIT) by Qwen Pakistan. Code and data: MIT.
