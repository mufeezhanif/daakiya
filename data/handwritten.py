#!/usr/bin/env python3
"""Hand-written evaluation set: 28 realistic, messy order messages written one by one.

Not produced by generate.py and never used for training. Names, numbers and addresses
are invented. Writes data/eval_handwritten.jsonl in the same chat format as the other splits.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8").strip()
KEYS = ["customer_name", "phone", "city", "area", "address", "landmark", "items",
        "cod_amount", "payment", "missing"]
REQUIRED = ["customer_name", "phone", "city", "address", "items", "cod_amount"]


def L(name, phone, city, area, address, landmark, items, cod, payment="cod"):
    label = {"customer_name": name, "phone": phone, "city": city, "area": area, "address": address,
             "landmark": landmark, "items": [{"name": n, "qty": q} for n, q in items],
             "cod_amount": cod, "payment": payment}
    label["missing"] = [f for f in REQUIRED if label[f] is None or label[f] == []]
    return {k: label[k] for k in KEYS}


CASES = [
    ("AoA sis, mujhe black abaya size 52 chahiye. Naam Rabia Siddiqui, ghar no 14 gali 3 mohalla Islampura Sialkot, "
     "jamia masjid ke paas. 0321 4567891. Total kitna banay ga? COD karna hai",
     L("Rabia Siddiqui", "03214567891", "Sialkot", "Islampura", "House 14, Street 3", "near Jamia Masjid",
       [("black abaya size 52", 1)], None)),
    ("Salam! 2 lawn suit 3pc aur 1 chiffon dupatta bhej dein. Total 7,850 including delivery. Address: Flat 7C, "
     "Al-Rehman Apartments, Block 13-D Gulshan-e-Iqbal, Karachi. Number: +92 333 2145678. Name: Sana Memon",
     L("Sana Memon", "03332145678", "Karachi", "Gulshan-e-Iqbal Block 13-D", "Flat 7C, Al-Rehman Apartments", None,
       [("lawn suit 3pc", 2), ("chiffon dupatta", 1)], 7850)),
    ("Payment 3200 Easypaisa kar di hai screenshot check karein. Usman Tariq, House 221, Street 9, G-11/1 Islamabad. "
     "0300-5512398. Ek smart watch black color",
     L("Usman Tariq", "03005512398", "Islamabad", "G-11/1", "House 221, Street 9", None,
       [("smart watch black color", 1)], 0, "prepaid")),
    ("bhai DHA phase 2 mein bhejna hai, house 40 lane 3, number 03458876543, naam Hamza. 2 perfume 100ml, total 5000",
     L("Hamza", "03458876543", None, "DHA Phase 2", "House 40, Lane 3", None, [("perfume 100ml", 2)], 5000)),
    ("Order: kids frock size 4 x2\nTotal: 3,400\nNaam: Hina Bibi\nAddress: Makan 77, Gali 12, Peoples Colony No. 1, "
     "Faisalabad\nPhone: 0300-77123",
     L("Hina Bibi", None, "Faisalabad", "Peoples Colony No. 1", "House 77, Street 12", None,
       [("kids frock size 4", 2)], 3400)),
    ("saadhe chaar hazar ka bill hai na? COD. Bilal Ahmed, H# 9, St 2, Satellite Town Rawalpindi, opposite Allied Bank. "
     "0312 3456712. Order: men kurta shalwar",
     L("Bilal Ahmed", "03123456712", "Rawalpindi", "Satellite Town", "House 9, Street 2", "opposite Allied Bank",
       [("men kurta shalwar", 1)], 4500)),
    ("items 2,600 + 250 delivery. Naam Ayesha Noor, 0301-2233445, House 5-A Block K Model Town Lahore. Product: vitamin c "
     "serum aur sunblock",
     L("Ayesha Noor", "03012233445", "Lahore", "Model Town", "House 5-A, Block K", None,
       [("vitamin c serum", 1), ("sunblock", 1)], 2850)),
    ("1000 advance JazzCash kar diye hain, total 4200 tha, baqi rider ko dunga. Name: Zubair Khan, Hayatabad Phase 3 "
     "sector K-1 street 4 house 18 Peshawar, cell 0333 9012345, 1 power bank",
     L("Zubair Khan", "03339012345", "Peshawar", "Hayatabad Phase 3", "House 18, Street 4, Sector K-1", None,
       [("power bank", 1)], 3200)),
    ("F-10/3 house 12 street 41 bhej dein, Maryam, 03215566778, 2 jersey hijab, 1100 total",
     L("Maryam", "03215566778", "Islamabad", "F-10/3", "House 12, Street 41", None, [("jersey hijab", 2)], 1100)),
    ("Name Danish Rana, number 0300 1112223. House 88 Street 6 Wapda Town Multan. 1 leather wallet total 1500. "
     "sorry ghalat number likha, sahi 0300 1112233 hai",
     L("Danish Rana", "03001112233", "Multan", "Wapda Town", "House 88, Street 6", None,
       [("leather wallet", 1)], 1500)),
    ("plz bhej dein: 1 honey 1kg, address house 301 block C valencia town lahore, 0346 7788990, total 2400",
     L(None, "03467788990", "Lahore", "Valencia Town", "House 301, Block C", None, [("honey 1kg", 1)], 2400)),
    ("Hello, I'd like to order 3 cushion covers set. Please deliver to Plot 45, Street 11, I-8/4, Islamabad. Recipient: "
     "Saima Tariq. Contact: 0092-321-9988776. I'll pay cash on delivery, Rs. 4,500 total.",
     L("Saima Tariq", "03219988776", "Islamabad", "I-8/4", "Plot 45, Street 11", None,
       [("cushion covers set", 3)], 4500)),
    ("3.5k total, cod. Naveed, 0345-1239876, house 17, gali 8, mohalla Rehmanpura, Lahore. 1 waistcoat",
     L("Naveed", "03451239876", "Lahore", "Rehmanpura", "House 17, Street 8", None, [("waistcoat", 1)], 3500)),
    ("bhai mera parcel 2 joggers L size aur ek hoodie ghar no 412 street 19 sector b bahria town rawalpindi near shell "
     "pump 03007894561 ali hassan total 5600 cod",
     L("Ali Hassan", "03007894561", "Rawalpindi", "Bahria Town", "House 412, Street 19, Sector B", "near Shell Pump",
       [("joggers L size", 2), ("hoodie", 1)], 5600)),
    ("Karachi Clifton block 5 bhej dein, Sobia, 03332211445, 1 ladies handbag 3800",
     L("Sobia", "03332211445", "Karachi", "Clifton Block 5", None, None, [("ladies handbag", 1)], 3800)),
    ("Wohi order jo kal baat hui thi, confirm. Naam Hafsa Javed, House 70, Street 2, Johar Town Block G1, Lahore, "
     "0302 6654321, total 2900",
     L("Hafsa Javed", "03026654321", "Lahore", "Johar Town", "House 70, Street 2, Block G1", None, [], 2900)),
    ("Meezan mein 5,400 transfer kar diye. Parcel: 2 desi ghee 1kg. Deliver to: House 9, Street 15, Gulgasht Colony, "
     "Multan. Receiver: Tariq Mahmood, 03017766554",
     L("Tariq Mahmood", "03017766554", "Multan", "Gulgasht Colony", "House 9, Street 15", None,
       [("desi ghee 1kg", 2)], 0, "prepaid")),
    ("Asalam o alaikum, Larkana bhejna hai, Sachal Colony house 56, naam Kamran Akhtar, 0346-5544332, 1 kashmiri shawl, "
     "4800 COD",
     L("Kamran Akhtar", "03465544332", "Larkana", "Sachal Colony", "House 56", None, [("kashmiri shawl", 1)], 4800)),
    ("pindi, chaklala scheme 3, house 102 street 7, naam Fatima, number +923114455667, 1 school bag, dhai hazar",
     L("Fatima", "03114455667", "Rawalpindi", "Chaklala Scheme 3", "House 102, Street 7", None,
       [("school bag", 1)], 2500)),
    ("Main Kashif bol raha hoon, parcel meri ammi Shamim Akhtar ke naam pe bhejna. House 65, Street 3, Shah Rukn-e-Alam "
     "Colony Block E, Multan. 0300 6611223. 1 prayer mat, 1 attar 12ml. Total 1,950",
     L("Shamim Akhtar", "03006611223", "Multan", "Shah Rukn-e-Alam Colony", "House 65, Street 3, Block E", None,
       [("prayer mat", 1), ("attar 12ml", 1)], 1950)),
    ("Order: 2 baby romper set\nTotal: 2,600\nName: Komal Shah\nAddress: House 31, Street 10, Township Sector A1, Lahore\n"
     "Phone: 042-35761234",
     L("Komal Shah", None, "Lahore", "Township", "House 31, Street 10, Sector A1", None,
       [("baby romper set", 2)], 2600)),
    ("Quetta, Jinnah Town house 8 street 2, naam Zainab Baloch, 0336 7788123, 1 dry fruit mix 500g + 1 green tea box, "
     "2700 + 200 delivery",
     L("Zainab Baloch", "03367788123", "Quetta", "Jinnah Town", "House 8, Street 2", None,
       [("dry fruit mix 500g", 1), ("green tea box", 1)], 2900)),
    ("Latifabad unit 7 Hyderabad, house C-45, naam Uzma Soomro, 03003322110, 3 ajrak, total chay hazar",
     L("Uzma Soomro", "03003322110", "Hyderabad", "Latifabad Unit 7", "House C-45", None, [("ajrak", 3)], 6000)),
    ("NAME AHMED BUTT. CELL 0314-5566778. ADD HOUSE 19 STREET 4 GULBERG III LAHORE. ITEM WIRELESS EARBUDS. TOTAL 3200 COD",
     L("Ahmed Butt", "03145566778", "Lahore", "Gulberg III", "House 19, Street 4", None, [("wireless earbuds", 1)], 3200)),
    ("Salam, karachi DHA phase 6, house 12 lane 4, opposite chase up, Hassan Zaidi 03451122334, 1 perfume 100ml, total "
     "2800, easypaisa kar diya",
     L("Hassan Zaidi", "03451122334", "Karachi", "DHA Phase 6", "House 12, Lane 4", "opposite Chase Up",
       [("perfume 100ml", 1)], 0, "prepaid")),
    ("Chak No. 44/12-L, Tehsil Chichawatni, District Sahiwal. Naam Muhammad Aslam, 03007654321, 2 desi ghee 1kg, COD 6400",
     L("Muhammad Aslam", "03007654321", "Chichawatni", "Chak 44/12-L", None, None, [("desi ghee 1kg", 2)], 6400)),
    ("السلام علیکم. Naam Saima, House 50, Street 3, F-7/2 Islamabad, 0300-1239870. 1 ladies handbag, 3900 COD",
     L("Saima", "03001239870", "Islamabad", "F-7/2", "House 50, Street 3", None, [("ladies handbag", 1)], 3900)),
    ("Model town lhr, H 22 blk Q, 0333-4445556, Bushra, 1 cotton kurti M, Rs1800/-",
     L("Bushra", "03334445556", "Lahore", "Model Town", "House 22, Block Q", None, [("cotton kurti M", 1)], 1800)),
]


def main():
    out = ROOT / "data" / "eval_handwritten.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for text, label in CASES:
            row = {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": text},
                                {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)}]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(out, len(CASES))


if __name__ == "__main__":
    main()
