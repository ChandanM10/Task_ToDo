"""Cross-lingual concept lexicon: Devanagari / romanised-Nepali surface forms -> English KB words.

Built from the vocabulary of the KB itself (the *-ne.md translations the business uploaded)
plus common Nepali question and verb forms. It is applied identically to the query and to
the index, so a romanised query, a Devanagari query and an English KB chunk meet on the
same English terms. Coverage is verified, not assumed: eval/retrieval_eval.py measures
recall on the labelled set and on a synthetic held-out set of queries this file never saw.
"""

# Each line: English expansion terms  <-  surface forms (romanised forms are spelling-folded
# by engine.text.fold_latin before lookup, so one spelling of each is enough).
_GROUPS: list[tuple[str, str]] = [
    # money
    ("price fee cost npr", "how_much parcha parne lagcha lagne shulka sulka mulya dam paisa rate charge charges rupees rs rupaiya पर्छ पर्ने लाग्छ लाग्ने शुल्क मूल्य दाम पैसा रुपैयाँ रकम कति_पर्छ"),
    ("monthly month", "mahina mahinako masik month monthly मासिक महिना महिनाको"),
    ("12 months year", "barsa barsha sal salko year yearly annual वर्ष बर्ष साल वार्षिक"),
    ("membership plan", "sadasyata yojana package plan membership सदस्यता योजना प्याकेज प्लान"),
    ("basic", "basic बेसिक"), ("plus", "plus प्लस"), ("premium", "premium primium प्रिमियम"),
    ("registration fee", "darta registration दर्ता"),
    ("discount", "chut chhut discount offer chuut छुट अफर सहुलियत"),
    ("student discount", "bidyarthi vidyarthi student college campus विद्यार्थी कलेज क्याम्पस"),
    ("couple discount", "jodi couple husband wife srimati श्रीमती श्रीमान जोडी"),
    ("corporate employees employer", "company office staff karmachari corporate employee कर्मचारी कम्पनी कर्पोरेट अफिस"),
    ("referral refer friend", "refer referral sathi friend साथी"),
    ("instalment emi pay later", "kista kistama kistabandi emi installment instalment किस्ता किस्तामा किस्ताबन्दी"),
    ("day pass", "daypass दैनिक"),
    ("all branch add-on", "sabai_sakha सबै_शाखा"),
    ("surcharge rooftop", "rooftop chhat रुफटप छत"),
    ("guest passes", "guest pahuna पाहुना"),
    ("locker rental", "locker लकर"),
    # time
    ("opening hours open", "khulcha khulchha khulne khula khulxa open opening hours samaya time खुल्छ खुल्ने खुला समय"),
    ("closed", "banda band closed close बन्द"),
    ("hours", "baje बजे"),
    ("sunday", "aaitabar aitabar aaitbar आइतबार आइतवार"), ("monday", "sombar सोमबार सोमवार"),
    ("tuesday", "mangalbar मंगलबार मङ्गलबार"), ("wednesday", "budhabar budhbar बुधबार"),
    ("thursday", "bihibar बिहीबार बिहिबार"), ("friday", "sukrabar शुक्रबार"),
    ("saturday", "sanibar शनिबार"), ("monday friday weekdays", "weekday weekdays hapta कामकाजको"),
    ("public holidays dashain", "dashain dasain dashai दशैं दसैं दशैँ"),
    ("public holidays laxmi puja", "tihar laxmi तिहार लक्ष्मी"),
    ("public holidays new year", "nayabarsa नयाँ_वर्ष"),
    ("public holidays", "chutti bida holiday festival chad बिदा छुट्टी चाड"),
    # places
    ("address location", "kaha kahaa kata thau thegana address location कहाँ ठेगाना"),
    ("branch", "sakha branch branches शाखा"),
    ("pokhara", "pokhara पोखरा"), ("chitwan", "chitwan चितवन"), ("biratnagar", "biratnagar विराटनगर"),
    ("parking car", "parking park gadi car गाडी कार पार्किङ पार्क"),
    ("two-wheeler parking", "bike motorcycle scooter scooty बाइक मोटरसाइकल स्कुटर"),
    # trial
    ("free trial", "trial free nishulka parikshan try निःशुल्क नि:शुल्क परीक्षण ट्रायल"),
    ("book", "book booking बुक बुकिङ"),
    # classes
    ("group classes", "class classes kaksha क्लास कक्षा"),
    ("yoga", "yoga yog योग"), ("zumba", "zumba जुम्बा"), ("hiit", "hiit"),
    ("spin indoor cycling bike studio", "spin cycling saikal स्पिन साइकल"),
    ("boxing", "boxing बक्सिङ बक्सिंग"), ("mma", "mma"), ("crossfit", "crossfit क्रसफिट"),
    ("pilates", "pilates पिलाटेस"),
    ("online recorded classes", "online ghar_bata recorded अनलाइन"),
    ("class schedule", "schedule talika तालिका"),
    # training
    ("personal training trainer pt", "personal trainer training coach prashikshan prashikshak pt प्रशिक्षण प्रशिक्षक ट्रेनर व्यक्तिगत"),
    ("session", "session satra सत्र"),
    # payments
    ("payment pay accept", "tirna tirne bhuktani payment pay भुक्तानी तिर्न तिर्ने"),
    ("esewa", "esewa इसेवा"), ("khalti", "khalti खल्ती"), ("fonepay qr", "fonepay phonepay फोनपे"),
    ("card visa mastercard", "card कार्ड"), ("ime pay", "ime आईएमई"), ("cash", "cash nagad नगद"),
    ("bank transfer", "bank बैंक"), ("cheque", "cheque check चेक"),
    ("receipts vat invoice", "bill receipt vat invoice बिल रसिद भ्याट"),
    # policies
    ("freeze", "freeze rokna roknu pause hold स्थगित रोक्न"),
    ("cancellation refund", "cancel radda rad refund firta रद्द फिर्ता"),
    ("transfer", "transfer hastantaran हस्तान्तरण"),
    # facilities
    ("sauna", "sauna sona सौना"), ("steam room", "steam स्टिम"), ("cold plunge", "plunge"),
    ("showers", "shower nuhaune सावर नुहाउने"), ("towel", "towel tauliya rumal तौलिया"),
    ("protein supplements", "protein supplement प्रोटिन सप्लिमेन्ट"),
    ("gym wear", "clothes kapada लुगा"),
    ("cafe", "cafe canteen क्याफे"),
    ("swimming pool", "swimming pool paudi पौडी स्विमिङ पुल"),
    ("physiotherapy rehab injuries", "physio physiotherapy rehab injury chot चोट फिजियो"),
    ("machines cardio free weights", "machine equipment मेसिन उपकरण"),
    # people
    ("age minimum guardian", "umer age chora chori baccha kids child उमेर छोरा छोरी बच्चा बालबालिका वर्षको"),
    ("pregnant medical clearance", "pregnant garbhavati गर्भवती"),
    ("medical clearance doctor", "doctor daktar डाक्टर चिकित्सक"),
    ("health par-q", "health swasthya स्वास्थ्य"),
    ("women-only hours women", "mahila women ladies female keti महिला केटी"),
    ("contact phone whatsapp email", "sampark contact phone email whatsapp viber सम्पर्क फोन इमेल ह्वाट्सएप"),
    ("gift cards vouchers", "gift voucher उपहार"),
]


def build() -> dict[str, list[str]]:
    from .text import fold_deva, fold_latin

    lex: dict[str, list[str]] = {}
    for expansion, forms in _GROUPS:
        terms = expansion.split()
        for form in forms.split():
            form = form.replace("_", " ")
            for part in [form]:
                key = fold_latin(part) if part.isascii() else fold_deva(part)
                lex.setdefault(key, [])
                lex[key] += [t for t in terms if t not in lex[key]]
    return lex


LEXICON = build()
