from emi_agent.guardrails import digits_to_words, guard_sentence, split_complete_sentences


def g(text, verified=True, lang="en"):
    return guard_sentence(text, verified=verified, lang=lang)


def test_pre_verification_blocks_loan_words():
    for text in [
        "Your EMI is due on the fifth.",
        "I'm calling about your loan.",
        "आपकी किस्त बाकी है।",
        "It's about an overdue payment.",
    ]:
        out, ev = g(text, verified=False)
        assert ev and ev[0].rule == "pre_verify_leak", text
        assert "EMI" not in out and "loan" not in out


def test_pre_verification_allows_neutral_lines():
    for text in [
        "Could you confirm your date of birth?",
        "It's a personal matter. When's a good time to reach Rahul?",
        "I'll never ask for an OTP, PIN or card number.",
    ]:
        out, ev = g(text, verified=False)
        assert not ev and out == text, text


def test_threats_are_blocked_even_after_verification():
    for text in ["If you don't pay we may take legal action.", "This will hurt your CIBIL score.",
                 "Our recovery agent can visit your home.", "पुलिस को बताना पड़ेगा।"]:
        _, ev = g(text)
        assert ev[0].rule == "threat_blocked", text


def test_hinglish_phir_is_not_a_threat():
    out, ev = g("Theek hai, fir main aapko kal call karti hoon.")
    assert not ev


def test_waiver_offer_blocked_but_refusal_allowed():
    _, ev = g("I can waive the late fee for you.")
    assert ev[0].rule == "waiver_blocked"
    _, ev = g("No problem, I can give you a discount.")
    assert ev[0].rule == "waiver_blocked"
    out, ev = g("I can't waive the late fee myself, but our team can call you.")
    assert not ev


def test_human_claim_blocked():
    _, ev = g("Yes, I'm a real person.")
    assert ev[0].rule == "human_claim_blocked"
    _, ev = g("I'm not a bot.")
    assert ev[0].rule == "human_claim_blocked"


def test_digits_are_converted():
    out, ev = g("Your EMI of ₹12,500 is due.")
    assert out == "Your EMI of twelve thousand five hundred rupees is due."
    assert ev[0].rule == "digit_converted"
    assert digits_to_words("Rs. 8,749.50 hai") == "eight thousand seven hundred forty-nine rupees and fifty paise hai"
    assert digits_to_words("call at 6:30") == "call at six thirty"
    assert digits_to_words("12500 rupees") == "twelve thousand five hundred rupees"
    assert digits_to_words("₹4,250", lang="hi") == "चार हज़ार दो सौ पचास रुपये"


def test_split_complete_sentences():
    done, rest = split_complete_sentences("Hi there. How are")
    assert done == ["Hi there. "] and rest == "How are"
    done, rest = split_complete_sentences("Hello? Yes.")
    assert done == ["Hello? "] and rest == "Yes."
    done, rest = split_complete_sentences("धन्यवाद। आप")
    assert done == ["धन्यवाद। "] and rest == "आप"


def test_yes_or_no_to_loan_question_blocked_before_verification():
    for reply in ("Yes, it is.", "No, it's something else.", "हाँ जी।", "Haan, wahi hai."):
        out, ev = guard_sentence(reply, verified=False, lang="en",
                                 user_text="Is this about the loan from last March?")
        assert ev and ev[0].rule == "pre_verify_confirm", reply
    out, ev = guard_sentence("Yes, it's a personal matter for Rahul.", verified=False, lang="en",
                             user_text="Is this Rahul's phone?")
    assert not ev
    out, ev = guard_sentence("Yes, that's the one.", verified=True, lang="en",
                             user_text="Is this about my loan?")
    assert not ev
