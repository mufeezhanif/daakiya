# Daakiya (ڈاکیا)

**Offline courier booking from messy WhatsApp orders.** A fine-tuned Qwen3-1.7B reads a Pakistani cash-on-delivery order written the way customers actually type it (English, Roman Urdu or a mix) and returns a courier-ready booking: receiver, phone, city, area, address, landmark, items, COD amount, payment type, and the details the seller still has to ask for. It runs on a CPU. No GPU and no cloud AI API.

Built for the [Qwen Local Hackathon 2026](https://luma.com/zymwkh7c) by Qwen Pakistan.

[Live demo (free CPU Space)](https://huggingface.co/spaces/someone786/daakiya) · [GGUF model](https://huggingface.co/someone786/daakiya-qwen3-1.7b-GGUF) · [LoRA adapter and evidence](https://huggingface.co/someone786/daakiya-qwen3-1.7b-lora) · [Training notebook](https://colab.research.google.com/github/mufeezhanif/daakiya/blob/main/train/daakiya_colab.ipynb)

## The problem

Small online sellers in Pakistan take most orders in chat: Instagram DMs, WhatsApp and Facebook. Payment is usually cash on delivery. Every order then has to be typed into a courier portal by hand, and customer messages look like this:

> pindi, chaklala scheme 3, house 102 street 7, naam Fatima, number +923114455667, 1 school bag, dhai hazar

The seller has to know that *pindi* is Rawalpindi, that *+923114455667* must become *03114455667*, and that *dhai hazar* is Rs 2,500. They also have to notice what is missing or ambiguous. *DHA Phase 2* exists in Lahore, Karachi and Islamabad, so the parcel cannot be booked until the customer says which city. A bad booking means a failed delivery and a return shipment the seller pays for.

## What Daakiya returns

```json
{"customer_name": "Fatima", "phone": "03114455667", "city": "Rawalpindi", "area": "Chaklala Scheme 3",
 "address": "House 102, Street 7", "landmark": null, "items": [{"name": "school bag", "qty": 1}],
 "cod_amount": 2500, "payment": "cod", "missing": []}
```

It also handles these cases:
- Phone formats such as `+92 300 …`, `0092-…` and `0300 123 4567`. Invalid or landline numbers are rejected.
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

**Live, nothing to install:** open the [Space](https://huggingface.co/spaces/someone786/daakiya). It runs on Hugging Face's free 2-vCPU CPU tier. Use **Compare** to see the stock base model on the same order.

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
llama-server -m daakiya-qwen3-1.7b-Q4_K_M.gguf -c 2048 -ngl 0     # CPU only
DAAKIYA_BACKEND=llamacpp python app/server.py                       # web app on http://127.0.0.1:8765
```

**Reproduce training:** open the notebook in Colab with a T4, add a Hugging Face write token as the secret `HF_TOKEN`, then use Run all.

## Limitations

- The training data is synthetic. The hand-written set tests realism, but it is 28 messages written by one team, not a field study. Real seller chats would be the next evaluation.
- Names are kept as written. Items are kept as written and not mapped to a seller's catalogue.
- City inference covers the areas in the generator. An area the model has never seen may get a wrong city or a `null`.
- Urdu script beyond greetings is not covered.
- Prices are copied, not looked up. If the customer never states an amount, Daakiya asks instead of guessing.

## Credits

[Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0) · [Unsloth](https://github.com/unslothai/unsloth) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · training recipe adapted from [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) (MIT) by Qwen Pakistan. Code and data: MIT.
