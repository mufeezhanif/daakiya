#!/usr/bin/env python3
"""Generate the Daakiya dataset: WhatsApp COD order messages -> courier booking JSON.

Every name, phone number, address and order here is randomly generated. No real
customer data is used. The label for each message is computed from the same random
specification that produced the message, so labels are exact by construction.

Splits
  train, valid, eval : in-distribution (same cities, phrase pools and styles)
  eval_ood           : unseen cities, unseen phrasings and an unseen run-on style
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8").strip()
KEYS = ["customer_name", "phone", "city", "area", "address", "landmark", "items",
        "cod_amount", "payment", "missing"]
REQUIRED = ["customer_name", "phone", "city", "address", "items", "cod_amount"]

# ----------------------------------------------------------------------------- places
# area tuple: (canonical, render variants, unique_to_city, block kind, block values)
AMBIGUOUS = {
    "DHA Phase 2": (["DHA Phase 2", "DHA phase 2", "D.H.A Phase-2", "DHA Ph 2", "phase 2 DHA"],
                    ["Lahore", "Karachi", "Islamabad"]),
    "Bahria Town": (["Bahria Town", "bahria town", "Bahria town"], ["Lahore", "Karachi", "Rawalpindi"]),
    "Satellite Town": (["Satellite Town", "satellite town", "Satellite town"],
                       ["Rawalpindi", "Gujranwala", "Quetta", "Sargodha", "Bahawalpur"]),
    "Model Town": (["Model Town", "model town", "Model town"], ["Lahore", "Gujranwala", "Sialkot", "Rahim Yar Khan"]),
    "Saddar": (["Saddar", "saddar", "Sadar"], ["Karachi", "Rawalpindi", "Peshawar"]),
    "Cantt": (["Cantt", "cantt", "Cantonment"], ["Lahore", "Multan", "Sialkot"]),
    "Wapda Town": (["Wapda Town", "wapda town", "WAPDA Town"], ["Lahore", "Multan", "Gujranwala"]),
    "Gulberg": (["Gulberg", "gulberg"], ["Lahore", "Faisalabad"]),
    "Peoples Colony": (["Peoples Colony", "peoples colony", "People's Colony"], ["Faisalabad", "Gujranwala"]),
}
AMBIG_BLOCKS = {
    "DHA Phase 2": ("Sector", ["A", "B", "C", "Q", "T"]),
    "Bahria Town": ("Sector", ["A", "B", "C", "D", "E", "F"]),
    "Model Town": ("Block", ["A", "C", "G", "K", "L", "Q"]),
    "Wapda Town": ("Block", ["E1", "E2", "F1", "G2", "H3"]),
}

CITIES = {
    # ---- training cities
    "Lahore": (["Lahore", "lahore", "LHR", "lhr", "Lhr", "Lahore city"], [
        ("Johar Town", ["Johar Town", "johar town", "Johar town", "M.A Johar Town"], True, "Block", ["G1", "R2", "J3", "E2", "K", "P"]),
        ("Gulberg III", ["Gulberg III", "gulberg 3", "Gulberg-3", "gulberg III"], True, None, []),
        ("Valencia Town", ["Valencia Town", "valencia town", "Valencia"], True, "Block", ["A", "C", "F", "H"]),
        ("Shadman", ["Shadman", "shadman"], True, None, []),
        ("Lake City", ["Lake City", "lake city"], True, "Sector", ["M-2", "M-3", "M-7"]),
        ("DHA Phase 5", ["DHA Phase 5", "DHA phase 5", "D.H.A Phase-5", "DHA Ph 5", "phase 5 DHA"], False, "Block", ["A", "B", "C", "D", "L"]),
        ("Allama Iqbal Town", ["Allama Iqbal Town", "Iqbal Town", "iqbal town"], False, "Block", ["Hunza", "Karim", "Kashmir", "Ravi"]),
        ("Township", ["Township", "township"], False, "Sector", ["A1", "B2", "C1"]),
        ("Samanabad", ["Samanabad", "samanabad"], False, None, []),
    ]),
    "Karachi": (["Karachi", "karachi", "KHI", "khi", "Krachi"], [
        ("Gulshan-e-Iqbal Block 13-D", ["Gulshan-e-Iqbal Block 13-D", "gulshan e iqbal block 13 D", "Gulshan-e-Iqbal 13-D", "gulshan iqbal blk 13-D"], True, None, []),
        ("Gulistan-e-Jauhar Block 15", ["Gulistan-e-Jauhar Block 15", "gulistan e johar block 15", "Jauhar block 15"], True, None, []),
        ("North Nazimabad Block H", ["North Nazimabad Block H", "north nazimabad blk H", "N. Nazimabad block H"], True, None, []),
        ("Clifton Block 5", ["Clifton Block 5", "clifton block 5", "Clifton blk 5"], True, None, []),
        ("PECHS Block 2", ["PECHS Block 2", "pechs block 2", "P.E.C.H.S Block 2"], True, None, []),
        ("Federal B Area Block 10", ["Federal B Area Block 10", "FB Area block 10", "F.B Area Block-10"], True, None, []),
        ("Bahadurabad", ["Bahadurabad", "bahadurabad"], True, None, []),
        ("Korangi No. 5", ["Korangi No. 5", "korangi 5", "Korangi number 5"], True, None, []),
        ("DHA Phase 6", ["DHA Phase 6", "DHA phase 6", "D.H.A Phase-6", "DHA Ph 6"], False, None, []),
    ]),
    "Islamabad": (["Islamabad", "islamabad", "ISB", "isb", "Isb"], [
        ("G-9/2", ["G-9/2", "G9/2", "g-9/2", "G 9/2"], True, None, []),
        ("F-10/3", ["F-10/3", "F10/3", "f-10/3", "F 10/3"], True, None, []),
        ("I-8/4", ["I-8/4", "I8/4", "i-8/4", "I 8/4"], True, None, []),
        ("G-11/1", ["G-11/1", "G11/1", "g-11/1"], True, None, []),
        ("E-11/3", ["E-11/3", "E11/3", "e-11/3"], True, None, []),
        ("G-13/1", ["G-13/1", "G13/1", "g 13/1"], True, None, []),
        ("F-7/2", ["F-7/2", "F7/2", "f-7/2"], True, None, []),
        ("Bani Gala", ["Bani Gala", "bani gala", "Banigala"], True, None, []),
        ("Bahria Enclave", ["Bahria Enclave", "bahria enclave"], True, "Sector", ["A", "B", "C", "H"]),
    ]),
    "Rawalpindi": (["Rawalpindi", "rawalpindi", "Pindi", "pindi", "RWP", "rwp"], [
        ("Chaklala Scheme 3", ["Chaklala Scheme 3", "chaklala scheme III", "Chaklala Scheme-3"], True, None, []),
        ("Westridge", ["Westridge", "westridge"], True, None, []),
        ("Adiala Road", ["Adiala Road", "adiala road"], True, None, []),
        ("Commercial Market", ["Commercial Market", "commercial market"], False, None, []),
    ]),
    "Faisalabad": (["Faisalabad", "faisalabad", "FSD", "fsd", "Faisal abad"], [
        ("D Ground", ["D Ground", "D-Ground", "d ground"], True, None, []),
        ("Susan Road", ["Susan Road", "susan road"], True, None, []),
        ("Satiana Road", ["Satiana Road", "satiana road", "Satyana Road"], True, None, []),
        ("Madina Town", ["Madina Town", "madina town"], False, None, []),
        ("Canal Road", ["Canal Road", "canal road"], False, None, []),
    ]),
    "Multan": (["Multan", "multan", "MLN", "Multan city"], [
        ("Gulgasht Colony", ["Gulgasht Colony", "gulgasht colony", "Gulgasht"], True, None, []),
        ("Shah Rukn-e-Alam Colony", ["Shah Rukn-e-Alam Colony", "shah rukne alam colony", "Shah Rukn e Alam Colony"], True, "Block", ["A", "B", "E", "F"]),
        ("Bosan Road", ["Bosan Road", "bosan road"], True, None, []),
    ]),
    "Peshawar": (["Peshawar", "peshawar", "PSH", "Pesh"], [
        ("Hayatabad Phase 3", ["Hayatabad Phase 3", "hayatabad phase 3", "Hayatabad Ph-3"], True, "Sector", ["K-1", "K-4", "L-2"]),
        ("Board Bazar", ["Board Bazar", "board bazaar", "Board bazar"], True, None, []),
        ("University Town", ["University Town", "university town"], False, None, []),
    ]),
    "Quetta": (["Quetta", "quetta", "QTA"], [
        ("Samungli Road", ["Samungli Road", "samungli road"], True, None, []),
        ("Shahbaz Town", ["Shahbaz Town", "shahbaz town"], True, None, []),
        ("Jinnah Town", ["Jinnah Town", "jinnah town"], False, None, []),
    ]),
    "Gujranwala": (["Gujranwala", "gujranwala", "GRW", "Gujjranwala"], [
        ("Gondlanwala Road", ["Gondlanwala Road", "gondlanwala road"], True, None, []),
        ("DC Road", ["DC Road", "D.C Road", "dc road"], False, None, []),
    ]),
    # ---- held-out cities (evaluation only)
    "Sialkot": (["Sialkot", "sialkot", "SKT"], [
        ("Ugoki", ["Ugoki", "ugoki"], True, None, []),
        ("Paris Road", ["Paris Road", "paris road"], True, None, []),
    ]),
    "Hyderabad": (["Hyderabad", "hyderabad", "Hyd", "HYD"], [
        ("Latifabad Unit 7", ["Latifabad Unit 7", "latifabad no 7", "Latifabad unit-7"], True, None, []),
        ("Hirabad", ["Hirabad", "hirabad"], True, None, []),
        ("Qasimabad", ["Qasimabad", "qasimabad"], False, None, []),
    ]),
    "Abbottabad": (["Abbottabad", "Abbotabad", "abbottabad", "ATD"], [
        ("Mandian", ["Mandian", "mandian"], True, None, []),
        ("Jinnahabad", ["Jinnahabad", "jinnah abad"], True, None, []),
        ("Supply Bazar", ["Supply Bazar", "supply bazaar"], False, None, []),
    ]),
    "Bahawalpur": (["Bahawalpur", "bahawalpur", "BWP"], [
        ("Model Town A", ["Model Town A", "model town A"], True, None, []),
        ("Baghdad-ul-Jadeed", ["Baghdad-ul-Jadeed", "baghdad ul jadeed"], True, None, []),
    ]),
    "Sargodha": (["Sargodha", "sargodha", "SGD"], [
        ("University Road", ["University Road", "university road"], False, None, []),
    ]),
    "Mardan": (["Mardan", "mardan"], [
        ("Sheikh Maltoon Town", ["Sheikh Maltoon Town", "sheikh maltoon town"], True, None, []),
    ]),
    "Rahim Yar Khan": (["Rahim Yar Khan", "rahim yar khan", "RYK"], [
        ("Abbasia Town", ["Abbasia Town", "abbasia town"], False, None, []),
    ]),
}
TRAIN_CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar", "Quetta", "Gujranwala"]
OOD_CITIES = ["Sialkot", "Hyderabad", "Abbottabad", "Bahawalpur", "Sargodha", "Mardan", "Rahim Yar Khan"]

BUILDINGS = ["Al-Noor Apartments", "Gulshan Heights", "Sky Tower", "Madina Residency", "Al-Habib Arcade",
             "Royal Residency", "Crystal Towers", "Al-Rehman Apartments"]

# ----------------------------------------------------------------------------- people and goods
FEMALE = ["Ayesha", "Fatima", "Hina", "Sana", "Maryam", "Zainab", "Iqra", "Amna", "Rabia", "Saima", "Nimra",
          "Mehwish", "Kiran", "Areeba", "Hafsa", "Laiba", "Sidra", "Bushra", "Farah", "Noor", "Anum", "Javeria",
          "Mahnoor", "Rimsha", "Uzma", "Shazia", "Asma", "Komal", "Aliya", "Sobia"]
MALE = ["Ali", "Ahmed", "Bilal", "Usman", "Hamza", "Hassan", "Hussain", "Umar", "Zain", "Fahad", "Imran", "Kashif",
        "Waqas", "Saad", "Arslan", "Danish", "Faisal", "Junaid", "Kamran", "Naveed", "Rizwan", "Shahzad", "Tariq",
        "Yasir", "Zubair", "Adeel", "Babar", "Haris", "Omer", "Talha"]
LAST = ["Khan", "Ahmed", "Malik", "Butt", "Chaudhry", "Qureshi", "Sheikh", "Raza", "Hussain", "Iqbal", "Javed",
        "Akhtar", "Siddiqui", "Abbasi", "Mirza", "Baig", "Shah", "Rana", "Bhatti", "Awan", "Gill", "Hashmi", "Zaidi",
        "Rizvi", "Memon", "Baloch", "Khattak", "Afridi", "Mughal", "Cheema", "Niazi", "Soomro", "Jatoi", "Warraich"]

ITEMS_TRAIN = [
    ("black abaya", 2800, 4500), ("maroon abaya size 54", 3200, 4800), ("lawn suit 3 piece", 2500, 4500),
    ("unstitched lawn suit", 1800, 3200), ("embroidered kurti", 1500, 2600), ("cotton kurti size M", 1200, 2000),
    ("chiffon dupatta", 700, 1400), ("jersey hijab", 450, 900), ("men kurta shalwar", 2500, 4000),
    ("waistcoat", 2200, 3800), ("joggers size L", 1200, 1800), ("hoodie", 1800, 2800), ("kids frock", 1100, 1900),
    ("baby romper set", 900, 1500), ("school bag", 1500, 2800), ("lunch box", 600, 1100),
    ("steel water bottle", 900, 1500), ("khussa size 7", 1500, 2500), ("sneakers size 9", 2500, 4500),
    ("leather wallet", 1200, 2200), ("ladies handbag", 2500, 4500), ("attar 12ml", 600, 1200),
    ("perfume 100ml", 1500, 3500), ("vitamin c serum", 900, 1800), ("sunblock spf 50", 1100, 1800),
    ("hair oil 200ml", 650, 1200), ("face wash", 500, 950), ("wireless earbuds", 2200, 4500),
    ("smart watch", 3500, 6500), ("power bank 10000mAh", 2800, 4200), ("type c cable", 350, 700),
    ("iphone 13 cover", 500, 900), ("bedsheet king size", 2200, 3800), ("cushion covers set", 1500, 2500),
    ("prayer mat", 900, 1600), ("glass bangles set", 500, 900), ("mehndi cones", 600, 900),
    ("honey 1kg", 1800, 2800), ("desi ghee 1kg", 2600, 3400), ("dry fruit mix 500g", 1800, 2600),
    ("green tea box", 450, 800), ("kitchen knife set", 1200, 2000),
]
ITEMS_OOD = [
    ("bridal clutch", 2200, 3800), ("peshawari chappal size 9", 2500, 4200), ("multani sohan halwa 1kg", 1400, 2200),
    ("kashmiri shawl", 3500, 6500), ("ajrak", 1200, 2200), ("football size 5", 2000, 3500),
    ("sindhi topi", 600, 1200), ("copper water bottle", 1600, 2600),
]

# weights for how the money is written: total, items + delivery, advance paid, prepaid, not given
MONEY_WEIGHTS = [0.62, 0.1, 0.05, 0.15, 0.08]

DIGIT_WORDS = {1: "ek", 2: "do", 3: "teen", 4: "char", 5: "paanch", 6: "chay", 7: "saat", 8: "aath", 9: "nau"}
QTY_WORDS = {1: ["ek", "aik"], 2: ["do"], 3: ["teen"], 4: ["char", "chaar"], 5: ["paanch"]}
LANDMARK_PLACES = ["Jamia Masjid", "Bilal Masjid", "Imtiaz Store", "Al-Fatah", "HBL Bank", "Allied Bank", "Meezan Bank",
                   "Govt Girls High School", "PSO Pump", "Shell Pump", "Utility Store", "Chase Up", "Medical Store",
                   "Govt Boys School", "Water Tank", "Children Park"]
LANDMARK_PLACES_OOD = ["Grid Station", "Railway Phatak", "Masjid-e-Noor", "Bank Alfalah", "Darbar Sharif"]

# ----------------------------------------------------------------------------- phrase pools
TRAIN_POOLS = {
    "greet": ["Assalam o alaikum", "AoA", "Salam", "Hi", "Hello", "Asalam-o-Alaikum", "Hi bhai", "Salam sis", "", ""],
    "intent": ["order confirm karna hai", "ye order book kar dein", "please book my order", "mujhe order karna hai",
               "I want to place an order", "order kar rahi hoon", "", ""],
    "name": ["mera naam {n} hai", "naam {n}", "my name is {n}", "this is {n}", "name: {n}", "{n} here"],
    "name_other": ["parcel {n} ke naam pe bhejna", "parcel {n} receive karenge",
                   "please send it to {n}", "receiver ka naam {n}"],
    "phone": ["number {p}", "mera number {p} hai", "contact {p}", "call on {p}", "phone {p}", "cell {p}"],
    "address": ["address: {a}", "pata {a} hai", "{a} pe deliver karna", "deliver at {a}", "ghar ka address {a}",
                "address {a}"],
    "city_sep": ["city {c}", "{c} bhejna hai", "shehar {c}", "{c} mein deliver karna", "city: {c}"],
    "items": ["{i} chahiye", "mujhe {i} order karna hai", "{i} bhej dein", "I want {i}", "order: {i}", "{i} please"],
    "total": ["total {a}", "bill {a}", "{a} total banta hai", "amount {a}", "total {a} hai na", "kul {a}"],
    "delivery": ["items {a} + delivery {d}", "{a} plus {d} delivery charges", "{a} aur delivery charges {d} alag se"],
    "advance": ["{v} advance Easypaisa kar diye hain, baqi COD", "{v} advance JazzCash kar diya, baqi cash on delivery"],
    "cod": ["COD", "cash on delivery", "payment delivery pe karunga", "COD please", "rider ko cash dungi", "", ""],
    "prepaid": ["payment Easypaisa pe kar di hai", "JazzCash se pay kar diya hai, screenshot bhej diya",
                "bank transfer done", "online payment kar di hai", "advance payment kar chuki hoon",
                "Meezan bank mein transfer kar diye hain"],
    "prepaid_amt": ["{a} Easypaisa kar diye hain", "{a} JazzCash se bhej diye", "{a} bank transfer kar diye"],
    "no_items": ["wahi wala order confirm hai", "jo story pe lagaya tha wohi chahiye"],
    "noise": ["jaldi bhej dein please", "kab tak aa jayega?", "shaam 5 ke baad deliver karna", "call kar ke aana",
              "JazakAllah", "Shukriya", "thank you", "plz confirm", "gift wrap kar dena", "Jumma se pehle chahiye"],
    "fix_phone": ["sorry number galat likha, sahi {p} hai", "correction: number {p} hai", "pehla number ghalat tha, ye wala {p}"],
    "fix_house": ["sorry ghar number {h1} nahi {h2} hai", "correction: house {h2}, {h1} nahi"],
    "house": ["House {n}", "house {n}", "H# {n}", "H.No {n}", "H no. {n}", "house no {n}", "ghar number {n}",
              "ghar no {n}", "makan no {n}", "makan {n}"],
    "plot": ["Plot {n}", "plot no {n}", "plot # {n}"],
    "flat": ["Flat {n}", "flat no {n}", "Flat #{n}", "apartment {n}"],
    "street": ["Street {s}", "street {s}", "St {s}", "St# {s}", "street no {s}", "gali {s}", "gali no {s}", "gali number {s}"],
    "lane": ["Lane {s}", "lane {s}"],
    "block": ["Block {b}", "block {b}", "blk {b}", "{b} block"],
    "sector": ["Sector {b}", "sector {b}"],
    "near": ["near {p}", "{p} ke paas", "{p} ke qareeb", "nazdeek {p}", "close to {p}"],
    "opposite": ["opposite {p}", "opp {p}", "{p} ke samne", "in front of {p}"],
    "behind": ["behind {p}", "{p} ke peechay", "{p} ke peeche"],
    "qty": ["{q} {i}", "{i} x{q}", "{i} ({q} pcs)", "{w} {i}", "{i} {q} wale", "{q} pcs {i}", "{i} qty {q}"],
    "qty1": ["{i}", "1 {i}", "ek {i}", "aik {i}", "{i} x1"],
    "joiner": [", ", " aur ", " and ", " + "],
    "money": ["{n}", "{c}", "Rs {n}", "Rs. {n}", "Rs.{c}/-", "{n}/-", "PKR {n}", "{n} rs", "{n} rupay", "{n} rupees"],
    "form_name": ["Name:", "Naam:", "Customer:"],
    "form_phone": ["Phone:", "Contact:", "Mobile:", "Cell:", "Number:"],
    "form_address": ["Address:", "Pata:", "Add:"],
    "form_city": ["City:", "Shehar:"],
    "form_items": ["Order:", "Items:", "Product:"],
    "form_total": ["Total:", "Amount:", "Bill:", "COD:"],
    "form_landmark": ["Landmark:", "Nishani:"],
    "phone_fmt": ["plain", "dash", "space", "intl", "intl_compact", "92", "split3"],
}
OOD_POOLS = {
    "greet": ["Assalam u alaikum wa rahmatullah", "Hey", "Adaab", "Salaam bhaijaan", ""],
    "intent": ["parcel bhijwana hai", "dispatch kar dein", "ye cheez book karni hai", ""],
    "name": ["{n} bol rahi hoon", "receiver {n} hain", "parcel pe naam {n} likhna", "{n} speaking"],
    "name_other": ["parcel pe {n} ka naam likhna", "parcel mere cousin {n} ke liye hai"],
    "phone": ["is number pe rabta karein {p}", "whatsapp/call {p}", "rider {p} pe call kare", "mob {p}"],
    "address": ["parcel {a} bhejna", "location {a}", "{a} aa jana", "drop at {a}"],
    "city_sep": ["{c} wala parcel hai", "shehar: {c}", "{c} ka order"],
    "items": ["{i} book kar lein", "{i} pack kar dein", "please dispatch {i}", "{i} bhejwa dein"],
    "total": ["{a} cash dunga", "{a} bante hain", "payable {a}", "total bill {a} hua"],
    "delivery": ["{a} jama {d} delivery", "{a} + {d} shipping"],
    "advance": ["{v} pehle hi Raast kar diye, baqi rider ko"],
    "cod": ["paisay ghar pe milenge", "parcel aane pe payment", "cash hi dunga"],
    "prepaid": ["Raast se bhej diye hain", "SadaPay se payment kar di", "NayaPay pe pay ho gaya"],
    "prepaid_amt": ["{a} Raast kar diye", "{a} SadaPay se bhej diye"],
    "no_items": ["pichla wala order dobara chahiye"],
    "noise": ["parcel pe price na likhna", "rider ko bolna ghanti bajaye", "Allah hafiz", "fragile hai, dhyan se"],
    "fix_phone": ["number update kar lein: {p}", "ghalti ho gayi, number {p} hai"],
    "fix_house": ["ghar {h1} nahi, {h2} likh lein"],
    "house": ["Home #{n}", "kothi {n}", "ghar #{n}"],
    "plot": ["plot number {n}"],
    "flat": ["flat #{n}"],
    "street": ["gali #{s}", "st.{s}", "street#{s}"],
    "lane": ["lane no {s}"],
    "block": ["blk-{b}", "block# {b}"],
    "sector": ["sec {b}"],
    "near": ["{p} ke sath", "{p} ke nazdeek"],
    "opposite": ["{p} ke bilkul samne"],
    "behind": ["{p} ke pichli taraf"],
    "qty": ["{i} - {q} adad", "{q} nos {i}", "{i} {w} pieces"],
    "qty1": ["{i} 1 adad", "single {i}"],
    "joiner": [" saath mein ", " & ", " / "],
    "money": ["{c} PKR", "Rs {c}.00", "{n}rs"],
    "form_name": ["Recipient:", "Receiver:"],
    "form_phone": ["Ph#", "WhatsApp:"],
    "form_address": ["Deliver to:", "Ghar ka pata:"],
    "form_city": ["Town/City:"],
    "form_items": ["Parcel:", "Saman:"],
    "form_total": ["Payable:", "Raqam:"],
    "form_landmark": ["Pehchan:"],
    "phone_fmt": ["0092", "intl_dash", "dot"],
}


# ----------------------------------------------------------------------------- helpers
def title(name):
    return " ".join(w[:1].upper() + w[1:].lower() for w in name.split())


def money_words(n):
    """Roman Urdu spelling of a rupee amount, or None when there is no common spoken form."""
    if n >= 10000 or n < 1000 or n % 100:
        return None
    t, h = divmod(n, 1000)
    if n == 1500:
        return "dedh hazar"
    if n == 2500:
        return "dhai hazar"
    if h == 500:
        return f"saadhe {DIGIT_WORDS[t]} hazar"
    if h == 0:
        return f"{DIGIT_WORDS[t]} hazar"
    return f"{DIGIT_WORDS[t]} hazar {DIGIT_WORDS[h // 100]} sau"


def render_money(rng, n, P, allow_words=True):
    options = list(P["money"])
    if n % 100 == 0:
        options.append("{k}k")
    words = money_words(n) if allow_words else None
    if words and rng.random() < 0.25:
        return words
    fmt = rng.choice(options)
    return fmt.format(n=n, c=f"{n:,}", k=f"{n / 1000:g}")


def gen_phone(rng):
    prefix = rng.choice(["300", "301", "302", "303", "304", "305", "306", "307", "308", "309", "310", "311", "312",
                         "313", "314", "315", "316", "320", "321", "322", "323", "324", "330", "331", "332", "333",
                         "334", "335", "336", "340", "341", "342", "343", "344", "345", "346", "347"])
    return "0" + prefix + "".join(str(rng.randint(0, 9)) for _ in range(7))


def render_phone(rng, p, P):
    d = p[1:]
    fmt = rng.choice(P["phone_fmt"])
    return {
        "plain": p, "dash": p[:4] + "-" + p[4:], "space": p[:4] + " " + p[4:],
        "intl": "+92 " + d[:3] + " " + d[3:], "intl_compact": "+92" + d, "92": "92" + d,
        "split3": p[:4] + " " + p[4:7] + " " + p[7:], "0092": "0092-" + d[:3] + "-" + d[3:],
        "intl_dash": "+92-" + d[:3] + "-" + d[3:], "dot": p[:4] + "." + p[4:],
    }[fmt]


def broken_phone(rng, p):
    i = rng.randint(4, 10)
    bad = p[:i] + p[i + 1:] if rng.random() < 0.6 else p[:i] + str(rng.randint(0, 9)) + p[i:]
    return rng.choice([bad, bad[:4] + "-" + bad[4:]])


def pick(rng, P, key, **kw):
    return rng.choice(P[key]).format(**kw)


def mixed_pools(rng, ood):
    """OOD messages draw each phrase family from the unseen pool with probability 0.6."""
    if not ood:
        return TRAIN_POOLS
    return {k: (OOD_POOLS[k] if rng.random() < 0.6 else TRAIN_POOLS[k]) for k in TRAIN_POOLS}


# ----------------------------------------------------------------------------- one example
def make_example(rng, ood=False):
    P = mixed_pools(rng, ood)
    cities = OOD_CITIES if (ood and rng.random() < 0.7) else TRAIN_CITIES
    city = rng.choice(cities)
    aliases, own_areas = CITIES[city]
    ambiguous_here = [a for a, (_, cs) in AMBIGUOUS.items() if city in cs]

    # --- location scenario
    r = rng.random()
    city_written, area, area_unique_pool = True, None, [a for a in own_areas if a[2]]
    if r < 0.12 and area_unique_pool:
        city_written = False
        area = rng.choice(area_unique_pool)
    elif r < 0.22 and ambiguous_here:
        city_written = False
        name = rng.choice(ambiguous_here)
        bk, bv = AMBIG_BLOCKS.get(name, (None, []))
        area = (name, AMBIGUOUS[name][0], False, bk, bv)
    elif r < 0.26:
        area = None
    else:
        choices = list(own_areas) + [(n, AMBIGUOUS[n][0], False) + AMBIG_BLOCKS.get(n, (None, []))
                                     for n in ambiguous_here]
        area = rng.choice(choices)
    city_label = city if (city_written or (area and area[2])) else None

    # --- address
    addr_label, addr_render, house_fix = None, None, None
    if rng.random() < 0.92:
        kind = rng.choices(["house", "plot", "flat"], [0.75, 0.1, 0.15])[0]
        if kind == "flat":
            num = f"{rng.randint(1, 20)}{rng.choice('ABCD')}"
            building = rng.choice(BUILDINGS)
            label_parts, render_parts = [f"Flat {num}", building], [pick(rng, P, "flat", n=num), building]
        else:
            num = str(rng.randint(1, 999)) + (f"-{rng.choice('ABC')}" if rng.random() < 0.12 else "")
            if kind == "house" and rng.random() < 0.05:
                house_fix = num
                num = str(rng.randint(1, 999))
            label_parts = [("House " if kind == "house" else "Plot ") + num]
            shown = house_fix if house_fix else num
            render_parts = [pick(rng, P, kind, n=shown)]
            if rng.random() < 0.75:
                s = str(rng.randint(1, 60))
                lane = area is not None and area[0].startswith("DHA") and rng.random() < 0.5
                label_parts.append(("Lane " if lane else "Street ") + s)
                render_parts.append(pick(rng, P, "lane" if lane else "street", s=s))
        if area and area[3] and rng.random() < 0.6:
            b = rng.choice(area[4])
            label_parts.append(f"{area[3]} {b}")
            render_parts.append(pick(rng, P, "block" if area[3] == "Block" else "sector", b=b))
        addr_label = ", ".join(label_parts)
        addr_render = render_parts

    # --- landmark
    lm_label = lm_render = None
    if rng.random() < 0.45:
        kind = rng.choice(["near", "near", "opposite", "behind"])
        places = LANDMARK_PLACES_OOD + LANDMARK_PLACES if ood else LANDMARK_PLACES
        place = rng.choice(places)
        lm_label = f"{kind} {place}"
        shown = place.lower() if rng.random() < 0.3 else place
        lm_render = pick(rng, P, kind, p=shown)

    # --- person
    name_label = name_render = None
    rn = rng.random()
    if rn < 0.92:
        first = rng.choice(FEMALE + MALE)
        full = f"{first} {rng.choice(LAST)}" if rng.random() < 0.7 else first
        name_label = title(full)
        case = rng.random()
        name_render = full.lower() if case < 0.25 else (full.upper() if case < 0.3 else full)
    name_other = name_render is not None and rng.random() < 0.08

    # --- phone
    phone_label = phone_render = phone_fix = None
    rp = rng.random()
    if rp < 0.07:
        pass
    elif rp < 0.13:
        phone_render = broken_phone(rng, gen_phone(rng))
    else:
        phone_label = gen_phone(rng)
        phone_render = render_phone(rng, phone_label, P)
        if rng.random() < 0.05:
            phone_fix = phone_render
            phone_render = render_phone(rng, gen_phone(rng), P)

    # --- items and money
    items, total = [], 0
    if rng.random() < 0.97:
        pool = ITEMS_OOD + ITEMS_TRAIN if ood else ITEMS_TRAIN
        for name, lo, hi in rng.sample(pool, rng.choices([1, 2, 3], [0.6, 0.3, 0.1])[0]):
            q = rng.choices([1, 2, 3, 4], [0.6, 0.25, 0.1, 0.05])[0]
            items.append({"name": name, "qty": q})
            total += q * rng.randrange(lo, hi + 1, 50)
    mode = rng.choices(["total", "delivery", "advance", "prepaid", "none"], MONEY_WEIGHTS)[0]
    if not items and mode in ("delivery", "advance"):
        mode = "total"
    if not items:
        total = rng.randrange(1500, 6000, 100)
    payment, cod, money_seg = "cod", None, None
    if mode == "total":
        cod = total
        money_seg = pick(rng, P, "total", a=render_money(rng, total, P))
    elif mode == "delivery":
        d = rng.choice([150, 200, 250, 300])
        cod = total + d
        money_seg = pick(rng, P, "delivery", a=render_money(rng, total, P, allow_words=False), d=d)
    elif mode == "advance":
        v = rng.choice([500, 1000, 1500])
        while v >= total:
            total += 1000
        cod = total - v
        money_seg = pick(rng, P, "total", a=render_money(rng, total, P)) + ", " + pick(rng, P, "advance", v=v)
    elif mode == "prepaid":
        payment, cod = "prepaid", 0
        money_seg = (pick(rng, P, "prepaid_amt", a=render_money(rng, total, P)) if rng.random() < 0.5
                     else pick(rng, P, "prepaid"))
    cod_seg = None
    if payment == "cod" and mode != "advance":
        cod_seg = pick(rng, P, "cod") or None

    def render_items():
        if not items:
            return None
        out = []
        for it in items:
            if it["qty"] == 1:
                out.append(pick(rng, P, "qty1", i=it["name"]))
            else:
                w = rng.choice(QTY_WORDS[it["qty"]]) if it["qty"] in QTY_WORDS else str(it["qty"])
                out.append(pick(rng, P, "qty", i=it["name"], q=it["qty"], w=w))
        j = rng.choice(P["joiner"])
        return j.join(out)

    item_text = render_items()
    city_text = rng.choice(aliases) if city_written else None
    area_text = rng.choice(area[1]) if area else None

    # --- assemble address text
    city_inside = city_text is not None and rng.random() < 0.6
    loc_parts = (addr_render or []) + ([area_text] if area_text else []) + ([city_text] if city_inside else [])
    if loc_parts and rng.random() < 0.15:
        loc_parts = list(reversed(loc_parts))
    addr_text = rng.choice([", ", " ", ", "]).join(loc_parts) if loc_parts else None
    if addr_text and lm_render and rng.random() < 0.6:
        addr_text += rng.choice([", ", " ", " - "]) + lm_render
        lm_separate = None
    else:
        lm_separate = lm_render

    # --- label
    label = {
        "customer_name": name_label, "phone": phone_label, "city": city_label,
        "area": area[0] if area else None, "address": addr_label, "landmark": lm_label,
        "items": items, "cod_amount": cod, "payment": payment,
    }
    label["missing"] = [f for f in REQUIRED if label[f] is None or label[f] == []]

    # --- render message in one of several styles
    styles = ["chat", "chat", "chat", "form", "forward"] + (["runon", "runon"] if ood else [])
    style = rng.choice(styles)
    segs = []
    first_bits = [pick(rng, P, "greet"), pick(rng, P, "intent")]
    if name_render:
        segs.append(pick(rng, P, "name_other" if name_other else "name", n=name_render))
    if phone_render:
        segs.append(pick(rng, P, "phone", p=phone_render))
    if addr_text:
        segs.append(pick(rng, P, "address", a=addr_text))
    if city_text and not city_inside:
        segs.append(pick(rng, P, "city_sep", c=city_text))
    if lm_separate:
        segs.append(lm_separate)
    segs.append(pick(rng, P, "items", i=item_text) if item_text else pick(rng, P, "no_items"))
    if money_seg:
        segs.append(money_seg)
    if cod_seg:
        segs.append(cod_seg)
    rng.shuffle(segs)
    tail = []
    if rng.random() < 0.35:
        tail.append(pick(rng, P, "noise"))
    if phone_fix:
        tail.append(pick(rng, P, "fix_phone", p=phone_fix))
    if house_fix:
        tail.append(pick(rng, P, "fix_house", h1=house_fix, h2=label["address"].split(",")[0].split(" ", 1)[1]))
    if style == "form":
        lines = [b for b in first_bits if b]
        if name_render:
            lines.append(f"{pick(rng, P, 'form_name')} {name_render}")
        if phone_render:
            lines.append(f"{pick(rng, P, 'form_phone')} {phone_render}")
        if addr_text:
            lines.append(f"{pick(rng, P, 'form_address')} {addr_text}")
        if city_text and not city_inside:
            lines.append(f"{pick(rng, P, 'form_city')} {city_text}")
        if lm_separate:
            lines.append(f"{pick(rng, P, 'form_landmark')} {lm_separate}")
        lines.append(f"{pick(rng, P, 'form_items')} {item_text}" if item_text else pick(rng, P, "no_items"))
        if money_seg:
            lines.append(money_seg if mode != "total" else f"{pick(rng, P, 'form_total')} {render_money(rng, total, P)}")
        if cod_seg:
            lines.append(cod_seg)
        text = "\n".join(lines + tail)
    elif style == "forward":
        bits = [b for b in first_bits if b] + segs + tail
        lines, i, minute = [], 0, rng.randint(0, 40)
        hour, day = rng.randint(1, 11), rng.randint(20, 27)
        while i < len(bits):
            n = rng.randint(1, 3)
            lines.append(f"[{hour}:{minute:02d} pm, {day}/11/2026] Customer: " + ". ".join(bits[i:i + n]))
            i, minute = i + n, minute + rng.randint(0, 3)
        text = "\n".join(lines)
    elif style == "runon":
        text = " ".join(b for b in first_bits + segs + tail if b).lower()
        text = re.sub(r"(?<=\d),(?=\d)", "", text)
        text = re.sub(r"[,:]|\.(?=\s|$)", " ", text)
        text = " ".join(text.split())
    else:
        sep = rng.choice([". ", ", ", "\n", ". "])
        text = sep.join(b for b in first_bits + segs + tail if b)
    return text.strip(), {k: label[k] for k in KEYS}


def check(text, label):
    low = text.lower()
    if label["phone"]:
        digits = "".join(ch for ch in text if ch.isdigit())
        assert label["phone"][1:] in digits, (text, label)
    for it in label["items"]:
        assert it["name"].lower() in low, (it, text)
    if label["city"] is None:
        assert "city" in label["missing"]


def to_row(text, label):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
        {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)},
    ]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--train", type=int, default=720)
    ap.add_argument("--valid", type=int, default=60)
    ap.add_argument("--eval", type=int, default=100)
    ap.add_argument("--eval-ood", type=int, default=80)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, manifest = set(), {"seed": a.seed, "generator": "data/generate.py", "splits": {}}
    for split, n, ood in [("eval_ood", a.eval_ood, True), ("eval", a.eval, False),
                          ("valid", a.valid, False), ("train", a.train, False)]:
        rows = []
        while len(rows) < n:
            text, label = make_example(rng, ood)
            if text in seen:
                continue
            check(text, label)
            seen.add(text)
            rows.append(to_row(text, label))
        path = a.out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        manifest["splits"][split] = {"rows": n, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(split, n)
    manifest["train_cities"], manifest["ood_only_cities"] = TRAIN_CITIES, OOD_CITIES
    with (a.out / "manifest.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
