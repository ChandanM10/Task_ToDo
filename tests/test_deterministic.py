"""Cases written separately from conversations.jsonl, to check the deterministic steps on
inputs they were not tuned on.  Run: python -m pytest -q"""
import pytest

from engine.engine import classify, template_reply
from engine.guards import unsupported_numbers
from engine.leads import extract_branch, extract_lead, extract_name, extract_phone
from engine.retrieval import Index, family
from engine.text import lang_mode, skeleton


@pytest.mark.parametrize("msg,phone", [
    ("my no is 9851 234 567", "9851234567"),
    ("+977-980-1234567 ma call garnus", "9801234567"),
    ("फोन: ९७४१२३४५६७", "9741234567"),
    ("nine eight four one two three four five six seven", "9841234567"),
    ("नौ आठ चार एक दुई तीन चार पाँच छ सात", "9841234567"),
    ("number (984) 12-34-567 📞 please", "9841234567"),
    ("landline 01-5550123", "015550123"),
    ("invoice 9841234567 is wrong", None),            # labelled as something else
    ("membership id 9812345678", None),
    ("call 9801122334", None),                        # the business's own WhatsApp
    ("my number is 1234567890", None),                # fails the 97/98 rule
    ("I paid 3500, then 5200 later", None),
    ("I need 12 month plan for 2 people", None),
])
def test_phone(msg, phone):
    assert extract_phone(msg) == phone


def test_phone_echo_trap():
    hist = [{"role": "bot", "text": "Call us on 9812000000 any time."}]
    assert extract_phone("ok I will call 9812000000", hist) is None
    assert extract_phone("mine is 9812000001", hist) == "9812000001"


@pytest.mark.parametrize("msg,name", [
    ("My name is Anil Thapa, I want to join", "Anil Thapa"),
    ("i'm Kiran", "Kiran"),
    ("I'm looking for a plan", None),
    ("I am interested in yoga", None),
    ("mero nam sita sharma ho", "Sita Sharma"),
    ("मेरो नाम राम बहादुर हो", "राम बहादुर"),
    ("म गर्भवती छु", None),
])
def test_name(msg, name):
    assert extract_name(msg) == name


@pytest.mark.parametrize("msg,branch", [
    ("thamelma join garne", "Thamel"),
    ("baluatar ko time", "Baluwatar"),
    ("jhamshikhel branch", "Jhamsikhel"),
    ("झम्सिखेलमा", "Jhamsikhel"),
    ("Thamel or Baluwatar, which is closer?", None),  # ambiguous: don't guess
    ("which branch has sauna", None),
])
def test_branch(msg, branch):
    assert extract_branch(msg) == branch


@pytest.mark.parametrize("msg,mode", [
    ("Do you have lockers?", "en"),
    ("locker cha ki nai?", "ne_latin"),
    ("लकर छ?", "ne_deva"),
    ("locker छ कि नाइँ?", "mixed"),
])
def test_lang_mode(msg, mode):
    assert lang_mode(msg) == mode


@pytest.mark.parametrize("msg,intent", [
    ("mero naam Hari ho, 9841000000", "lead_only"),
    ("thank you so much", "thanks"),
    ("I'm Hari, what time do you open", "question"),
    ("Hari here, 9841000000, need the student discount details", "question"),
    ("you are useless", "question"),   # no lead, no thanks: let the model handle it
])
def test_classify(msg, intent):
    assert classify(msg, extract_lead(msg)) == intent


def test_template_asks_one_missing_field():
    lead = extract_lead("mero naam Hari ho")
    assert template_reply("lead_only", "ne_latin", lead).count("?") == 1


def test_numeric_guard():
    ctx = "Premium 8,500 per month. Jhamsikhel Premium costs an extra NPR 500 per month."
    assert unsupported_numbers("Premium at Jhamsikhel is NPR 9,000", ctx) == []
    assert unsupported_numbers("Premium is NPR 7,999", ctx) == ["7999"]
    assert unsupported_numbers("प्रिमियम रु. ८,५००", ctx) == []


def test_skeleton_loanwords():
    assert skeleton("parking") == skeleton("पार्किङ्ग")
    assert skeleton("transfer") == skeleton("ट्रान्सफर")


@pytest.mark.parametrize("q,doc", [
    ("locker kati parcha mahina ko?", "04-membership-pricing.md"),
    ("गाडी पार्क गर्ने ठाउँ छ?", "20-parking.md"),
    ("freeze garna milcha 2 hapta?", "15-freeze-policy.md"),
    ("PT session cancel garna kati ghanta agadi?", "11-personal-training.md"),
])
def test_retrieval_unseen_queries(q, doc):
    assert doc in {family(c.id) for c in Index().search(q, k=4)}
