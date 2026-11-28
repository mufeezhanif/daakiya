# Daakiya (ڈاکیا)

**Offline courier booking from messy WhatsApp orders.** A fine-tuned Qwen3-1.7B reads a Pakistani cash-on-delivery order written the way customers actually type it (English, Roman Urdu or a mix) and returns a courier-ready booking: receiver, phone, city, area, address, landmark, items, COD amount, payment type, and the details the seller still has to ask for. It runs on a CPU. No GPU and no cloud AI API.

Built for the [Qwen Local Hackathon 2026](https://luma.com/zymwkh7c) by Qwen Pakistan.

[Demo video (68 s)](https://x.com/mufeezhanif/status/2126708790586433822) · [CPU-only live demo (free Colab)](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/demo/daakiya_cpu_demo.ipynb) · [GGUF model (v2)](https://huggingface.co/someone786/daakiya-qwen3-1.7b-v2-GGUF) · [LoRA adapter and evidence (v2)](https://huggingface.co/someone786/daakiya-qwen3-1.7b-v2-lora) · [v1 evidence](https://huggingface.co/someone786/daakiya-qwen3-1.7b-lora/tree/main/evidence) · [Training notebook](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/train/daakiya_colab.ipynb)

## The problem

Small online sellers in Pakistan take most orders in chat: Instagram DMs, WhatsApp and Facebook. Payment is usually cash on delivery. Every order then has to be typed into a courier portal by hand, and customer messages look like this:

> pindi, chaklala scheme 3, house 102 street 7, naam Fatima, number +923114455667, 1 school bag, dhai hazar

The seller has to know that *pindi* is Rawalpindi, that *+923114455667* must become *03114455667*, and that *dhai hazar* is Rs 2,500. They also have to notice what is missing or ambiguous. *DHA Phase 2* exists in Lahore, Karachi and Islamabad, so the parcel cannot be booked until the customer says which city. A bad booking means a failed delivery and a return shipment the seller pays for.

## What Daakiya returns

This is a real held-out example from the hand-written test set. Both models got the same prompt and greedy decoding (outputs from the evaluation, before GGUF export).

> Meezan mein 5,400 transfer kar diye. Parcel: 2 desi ghee 1kg. Deliver to: House 9, Street 15, Gulgasht Colony, Multan. Receiver: Tariq Mahmood, 03017766554

**Base Qwen3-1.7B** books one instead of two, drops "1kg", and wants a COD amount for an order that is already paid:

```json
{"customer_name": "Tariq Mahmood", "phone": "03017766554", "city": "Multan", "area": "Gulgasht Colony", "address": "House 9, Street 15",
 "landmark": null, "items": [{"name": "desi ghee", "qty": 1}], "cod_amount": null, "payment": "prepaid", "missing": ["cod_amount", "landmark"]}
```

**Daakiya** reads *"Meezan mein 5,400 transfer kar diye"* as paid in advance, so the rider collects nothing:

```json
{"customer_name": "Tariq Mahmood", "phone": "03017766554", "city": "Multan", "area": "Gulgasht Colony", "address": "House 9, Street 15",
 "landmark": null, "items": [{"name": "desi ghee 1kg", "qty": 2}], "cod_amount": 0, "payment": "prepaid", "missing": []}
```

The released Q4_K_M GGUF gives the same booking on a CPU. The demo app then drafts the reply: *"Assalam o alaikum Tariq Mahmood! Aap ka order confirm hai: 2 x desi ghee 1kg. Payment mil gayi hai. …"*

The training data covers these cases. [Limitations](#limitations) lists the hand-written messages where v2 still gets them wrong.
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
Same system prompt, same held-out orders, greedy decoding. Base is the 4-bit Qwen3-1.7B with the adapter disabled. v1 and v2 are the same base with each adapter, before GGUF export. **v2 is the released model** (rule above).

| Test set | Booking-ready: base → v1 → v2 | Mean field accuracy: base → v1 → v2 | Valid JSON (v2) |
| --- | --- | --- | --- |
| In-distribution (100) | 0.0% → 85.0% → **91.0%** | 47.8% → 97.7% → **98.8%** | 100.0% |
| Unseen cities and phrasing (80) | 0.0% → 35.0% → **51.2%** | 42.0% → 84.5% → **88.8%** | 100.0% |
| Hand-written messages (28) | 0.0% → 57.1% → **71.4%** | 62.9% → 91.8% → **94.3%** | 100.0% |

<details><summary>Per-field accuracy, base → v2</summary>

| Field | In-distribution (100) | Unseen cities and phrasing (80) | Hand-written messages (28) |
| --- | --- | --- | --- |
| `customer_name` | 94.0% → 100.0% | 85.0% → 93.8% | 89.3% → 96.4% |
| `phone` | 70.0% → 99.0% | 73.8% → 100.0% | 92.9% → 96.4% |
| `city` | 43.0% → 93.0% | 42.5% → 68.8% | 82.1% → 96.4% |
| `area` | 60.0% → 100.0% | 57.5% → 82.5% | 67.9% → 89.3% |
| `address` | 18.0% → 100.0% | 17.5% → 95.0% | 60.7% → 85.7% |
| `landmark` | 67.0% → 100.0% | 55.0% → 95.0% | 96.4% → 100.0% |
| `items` | 38.0% → 100.0% | 27.5% → 80.0% | 42.9% → 96.4% |
| `cod_amount` | 42.0% → 99.0% | 37.5% → 92.5% | 39.3% → 92.9% |
| `payment` | 46.0% → 100.0% | 23.8% → 93.8% | 57.1% → 96.4% |
| `missing` | 0.0% → 97.0% | 0.0% → 86.2% | 0.0% → 92.9% |

</details>

**The app adds one code rule** after the model: `+92`/`0092` phone numbers are rewritten to `03XXXXXXXXX` ([eval/postprocess.py](eval/postprocess.py)), the same way for both models. With it, v2 booking-ready is 91.0% in-distribution, 51.2% on unseen cities and 71.4% hand-written. Every number in the table above is the model alone.

2 hand-written messages name a town that v2 added to training (Larkana, and Sahiwal as the district of a Chichawatni address). Without them, hand-written booking-ready is 57.7% for v1 and 73.1% for v2.

- v1: 720 training examples, 3 epochs, 15.3 minutes on a free Colab Tesla T4, peak 4.81 GB GPU memory. [Outputs and settings](https://huggingface.co/someone786/daakiya-qwen3-1.7b-lora/tree/main/evidence).
- v2: 1500 training examples, 2 epochs, 21.1 minutes on a free Kaggle Tesla T4, peak 4.82 GB GPU memory. [Outputs and settings](https://huggingface.co/someone786/daakiya-qwen3-1.7b-v2-lora/tree/main/evidence).

**CPU only, no GPU:** llama.cpp b12818 server, `-ngl 0`, 2 threads on Intel(R) Xeon(R) CPU @ 2.20GHz (free Google Colab CPU runtime, 13.6 GB RAM), 28 hand-written orders, model alone, greedy decoding:

| GGUF | File | RAM used | Seconds per order (median) | Generation speed | Booking-ready | Mean field accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Daakiya v2 Q4_K_M | 1.11 GB | 2.14 GB | 26.6 s | 4.9 tok/s | 64.3% | 91.4% |
| Daakiya v2 Q8_0 | 1.83 GB | 2.19 GB | 35.4 s | 3.6 tok/s | 64.3% | 91.4% |
| Base Qwen3-1.7B Q4_K_M | 1.11 GB | 2.14 GB | 31.4 s | 4.9 tok/s | 0.0% | 63.9% |

Exporting to Q4_K_M costs a net 2 of the 28 hand-written orders: 71.4% booking-ready for the adapter before export, 64.3% for the GGUF on CPU. [cpu_benchmark.json](results/v2/cpu_benchmark.json) has every number, made with [demo/daakiya_cpu_demo.ipynb](demo/daakiya_cpu_demo.ipynb).
<!-- RESULTS:END -->

**Booking-ready** means every field a courier needs is exactly right: receiver, phone, city, address, items, COD amount, payment type and the missing-fields list. One wrong digit or one wrong rupee counts as a failure.

### v2: more cities (decision rule fixed before the run finished)

v1 was wrong about the city in 30 of its 52 failed unseen-city orders. It had seen only nine cities, so it snapped new ones to a known city (Mardan became Multan) or read a multi-word city as a person ("Rahim Yar Khan" as the receiver). v2 retrains on [`data/train_v2.jsonl`](data/train_v2.jsonl), built by [`generate_v2.py`](data/generate_v2.py):
- v1's 720 orders, unchanged.
- 560 new orders from 87 other Pakistani cities and towns, multi-word names included (Dera Ghazi Khan, Toba Tek Singh, Mandi Bahauddin).
- 220 new orders from the v1 cities, with more delivery-charge and advance arithmetic.

v2 was designed after reading v1's unseen-city errors. The seven test cities, their areas and the test-only phrasings are still excluded from training. Every validation and test file is byte-identical to v1 (SHA-256 in [`data/manifest_v2.json`](data/manifest_v2.json)).

**Rule, committed before v2's results existed:** v2 replaces v1 only if both of these hold:
- Unseen-city booking-ready improves by at least 5 points.
- Neither the in-distribution set nor the hand-written set loses more than one order.

Otherwise v1 stays, and v2 is reported here as a negative result.

**Outcome: v2 passed and is the released model.**
- Unseen-city booking-ready went from 35.0% to 51.2% (+16.2 points). City accuracy there rose from 62.5% to 68.8%.
- Hand-written went from 57.1% to 71.4%, four more orders.
- In-distribution went from 85.0% to 91.0%.
- v2 trained on a free Kaggle T4 (21 minutes), after Colab's free T4 kept dropping sessions. The notebook runs on both.

## How it was built

**Task and schema.** One system prompt ([system_prompt.txt](system_prompt.txt)) defines ten fields and the rules. Both the base and fine-tuned models get exactly this prompt in every comparison, so the base model gets a fair chance.

**Data** ([data/](data/)): every example is synthetic. No real customer data was used.
- [`generate.py`](data/generate.py) builds orders from a random specification and computes the label from that same specification, so labels are exact by construction.
- The generator varies:
  - nine training cities with aliases (lhr, khi, isb, pindi…) in v1, plus 87 more cities and towns in v2
  - real area names, including sector, phase and block conventions
  - nine areas that exist in several cities
  - ten phone formats
  - Roman Urdu number words
  - four message styles: chat, form, forwarded WhatsApp log with timestamps, and run-on
  - corrections, recipients who aren't the sender, prepaid, advance and delivery-charge cases
  - missing and invalid fields
- Splits:
  - 720 train (v1) or 1,500 train (v2), 60 validation and 100 in-distribution test orders.
  - 80 out-of-distribution test orders. These use seven cities never seen in training, unseen phrasings and an unseen run-on style.
  - 28 hand-written messages ([`handwritten.py`](data/handwritten.py)), each written and labelled by hand. They include cases the generator never produces: a rural Chak address, a landline number, an Urdu-script greeting, an all-caps message and a mother receiving her son's order.

**Training** ([train/daakiya_colab.ipynb](train/daakiya_colab.ipynb)) ran on a free Colab T4 with Unsloth:
- QLoRA on a 4-bit Qwen3-1.7B, r=16, alpha=32, all attention and MLP projections.
- v1: 3 epochs on 720 orders. v2: 2 epochs on 1,500 orders. Learning rate 2e-4, effective batch 8.
- Loss on the answer only, with thinking disabled in the chat template.
- The notebook records base answers first with the adapter disabled, then trains and re-asks the same held-out prompts with greedy decoding.

**Scoring** ([eval/score.py](eval/score.py)): the same code runs on the GPU and CPU runs.
- An answer counts only if it parses as JSON.
- Phone, payment and COD are compared exactly.
- Name and city ignore case.
- Area, address and landmark ignore punctuation and spacing.
- Items compare as a multiset, and missing as a set.

**Quantization:** after merging, v2 is exported to GGUF Q4_K_M (about 1.1 GB), Q5_K_M and Q8_0. Q4_K_M and Q8_0 are benchmarked on a CPU-only llama.cpp server (table under Results).

## Run it

**Nothing to install:** open the [CPU demo notebook](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/demo/daakiya_cpu_demo.ipynb) on a free Colab **CPU** runtime (2 vCPU, no GPU) and use Run all. It benchmarks the GGUF files with llama.cpp, then opens the seller app. In the app, **Compare** shows the stock base model on the same order.

**On any laptop with Ollama:**

```bash
ollama run hf.co/someone786/daakiya-qwen3-1.7b-v2-GGUF:Q4_K_M
```

The GGUF repo carries Ollama's `template`, `system` and `params` files ([models/ollama/](models/ollama/)), so this one command uses the evaluation's non-thinking template, system prompt and greedy decoding. Or use the Modelfile:

```bash
git clone https://github.com/mufeezhanif/daakiya && cd daakiya
# download daakiya-qwen3-1.7b-v2-Q4_K_M.gguf from the v2 GGUF repo into models/
ollama create daakiya -f models/Modelfile
ollama run daakiya "Meezan mein 5,400 transfer kar diye. Parcel: 2 desi ghee 1kg. Deliver to: House 9, Street 15, Gulgasht Colony, Multan. Receiver: Tariq Mahmood, 03017766554"
```

**With llama.cpp:**

```bash
llama-server -m daakiya-qwen3-1.7b-v2-Q4_K_M.gguf --port 8081 -c 2048 -ngl 0   # fine-tuned, CPU only
llama-server -m Qwen3-1.7B-Q4_K_M.gguf --port 8082 -c 2048 -ngl 0           # optional: stock base for Compare
python app/server.py                                                         # web app on http://127.0.0.1:8765
```

**Reproduce training:** open the notebook in Colab with a T4 and use Run all. It asks for a Hugging Face write token only at the upload step, or reads the Colab secret `HF_TOKEN`. `DATA_VERSION = 'v1'` reproduces v1.

## Limitations

- The training data is synthetic. The hand-written set tests realism, but it is 28 messages written by one team, not a field study. Real seller chats would be the next evaluation.
- Names are kept as written. Items are kept as written and not mapped to a seller's catalogue.
- City inference covers the areas in the generator. Cities never seen in training are still the weakest point: v2's city accuracy is 68.8% on the unseen-city test (v1: 62.5%), against 93% in-distribution.
- These are v2's real errors on the 8 hand-written messages that are not fully right:
  - Spoken money: *dhai hazar* became 2000 instead of 2500, and *chay hazar* became 3000 instead of 6000.
  - Advance payment: "1000 advance … total 4200 tha, baqi rider ko" was marked as fully prepaid.
  - Receiver: "Main Kashif bol raha hoon, parcel meri ammi Shamim Akhtar ke naam pe" picked the sender.
  - Landline: `042-35761234` was accepted as a phone. Only mobiles should pass.
  - Rural address: "Chak No. 44/12-L, Tehsil Chichawatni, District Sahiwal" got Sahiwal (the district) as the city.
  - Small parsing misses: a block added to a flat address, "house C-45" split into two parts, and a size ("M") dropped from an item name.
- Next data round: spoken money spellings, advance phrasings, senders ordering for someone else, and landlines.
- The Q4_K_M GGUF is two hand-written orders lower than the adapter (71.4% to 64.3% booking-ready). One of its misses is *"bhai DHA phase 2 mein bhejna hai …"*: the adapter leaves the city empty and asks, but Q4_K_M on CPU guesses Islamabad.
- Urdu script beyond greetings is not covered.
- Prices are copied, not looked up. If the customer never states an amount, Daakiya asks instead of guessing.

## Credits

[Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0) · [Unsloth](https://github.com/unslothai/unsloth) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · training recipe adapted from [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) (MIT) by Qwen Pakistan. Code and data: MIT.
