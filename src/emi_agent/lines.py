"""Lines that code speaks word for word.

Anything that carries an amount, a date, a time or the AI disclosure comes from
here, so it can never drift. Everything else the LLM words itself, guided by
the examples in prompts.py. Hindi lines assume a female voice.

Three variants per line: "en", "hi" (Devanagari) and "hi-latn" (Latin script),
picked by the call language and HINDI_SCRIPT.
"""

from __future__ import annotations

LINES: dict[str, dict[str, str]] = {
    "opening": {
        "en": "Hi, I'm Lumen Finance's virtual assistant, and this call is recorded. Am I speaking with {full_name}?",
        "hi": "नमस्ते, मैं Lumen Finance की वर्चुअल असिस्टेंट हूँ, और यह कॉल रिकॉर्ड हो रही है। क्या मेरी बात {full_name} जी से हो रही है?",
        "hi-latn": "Namaste, main Lumen Finance ki virtual assistant hoon, aur yeh call record ho rahi hai. Kya meri baat {full_name} ji se ho rahi hai?",
    },
    "dob_readback": {
        "en": "I heard {dob}. Is that right?",
        "hi": "मैंने {dob} सुना। क्या यह सही है?",
        "hi-latn": "Maine {dob} suna. Kya yeh sahi hai?",
    },
    "last4_readback": {
        "en": "I heard {digits}. Is that right?",
        "hi": "मैंने {digits} सुना। क्या यह सही है?",
        "hi-latn": "Maine {digits} suna. Kya yeh sahi hai?",
    },
    "verify_retry": {
        "en": "Sorry, that doesn't match. Could you tell me the PIN code of your registered address instead?",
        "hi": "माफ़ कीजिए, यह मैच नहीं हुआ। क्या आप अपने registered address का पिन कोड बता सकते हैं?",
        "hi-latn": "Maaf kijiye, yeh match nahi hua. Kya aap apne registered address ka PIN code bata sakte hain?",
    },
    "pin_readback": {
        "en": "I heard {digits}. Is that right?",
        "hi": "मैंने {digits} सुना। क्या यह सही है?",
        "hi-latn": "Maine {digits} suna. Kya yeh sahi hai?",
    },
    "verify_failed": {
        "en": "Sorry, I can't confirm your details, so I'll stop here. You can reach us through the Lumen Finance app. Goodbye.",
        "hi": "माफ़ कीजिए, मैं आपकी डिटेल्स कन्फ़र्म नहीं कर पाई, इसलिए यहीं रुकती हूँ। आप Lumen Finance ऐप पर हमसे बात कर सकते हैं।",
        "hi-latn": "Maaf kijiye, main details confirm nahi kar paayi, isliye yahin rukti hoon. Aap Lumen Finance app par humse baat kar sakte hain.",
    },
    "purpose_upcoming": {
        "en": "Thanks, {first_name}. Your EMI of {amount} is due on {due}. Will you be able to pay by then?",
        "hi": "धन्यवाद {first_name} जी। आपकी {amount} की EMI {due} को ड्यू है। क्या आप तब तक पे कर पाएँगे?",
        "hi-latn": "Dhanyavaad {first_name} ji. Aapki {amount} ki EMI {due} ko due hai. Kya aap tab tak pay kar payenge?",
    },
    "purpose_overdue": {
        "en": "Thanks, {first_name}. Your EMI of {amount} was due on {due} and still shows unpaid. Would you like to pay it today?",
        "hi": "धन्यवाद {first_name} जी। आपकी {amount} की EMI {due} को ड्यू थी, और अभी पेंडिंग दिख रही है। क्या आप आज पे करना चाहेंगे?",
        "hi-latn": "Dhanyavaad {first_name} ji. Aapki {amount} ki EMI {due} ko due thi, aur abhi pending dikh rahi hai. Kya aap aaj pay karna chahenge?",
    },
    "link_sending": {
        "en": "Sure, I'm sending the payment link to your registered number now.",
        "hi": "ज़रूर, मैं अभी आपके रजिस्टर्ड नंबर पर पेमेंट लिंक भेज रही हूँ।",
        "hi-latn": "Zaroor, main abhi aapke registered number par payment link bhej rahi hoon.",
    },
    "link_slow": {
        "en": "It's taking a moment, just a few more seconds.",
        "hi": "थोड़ा समय लग रहा है, बस कुछ सेकंड।",
        "hi-latn": "Thoda time lag raha hai, bas kuch second.",
    },
    "link_sent": {
        "en": "Done, it should reach you in a minute. Is there anything else I can help with?",
        "hi": "हो गया, एक मिनट में आपको मिल जाएगा। क्या मैं और कुछ मदद कर सकती हूँ?",
        "hi-latn": "Ho gaya, ek minute mein aapko mil jayega. Kya main aur kuch madad kar sakti hoon?",
    },
    "link_failed": {
        "en": "Sorry, the link didn't go through just now. I'll have it sent to you by SMS shortly.",
        "hi": "माफ़ कीजिए, लिंक अभी नहीं जा पाया। मैं थोड़ी देर में SMS से भिजवा दूँगी।",
        "hi-latn": "Maaf kijiye, link abhi nahi ja paaya. Main thodi der mein SMS se bhijwa doongi.",
    },
    "promise_readback": {
        "en": "So that's {date}{amount_part}. I've noted it. Is that right?",
        "hi": "तो {date}{amount_part}। मैंने नोट कर लिया। सही है?",
        "hi-latn": "Toh {date}{amount_part}. Maine note kar liya. Sahi hai?",
    },
    "promise_amount_part": {
        "en": ", for {amount}",
        "hi": ", {amount}",
        "hi-latn": ", {amount}",
    },
    "date_past": {
        "en": "That date's already gone. Which date works for you?",
        "hi": "वह तारीख़ तो निकल चुकी है। आपके लिए कौन सी तारीख़ ठीक रहेगी?",
        "hi-latn": "Woh date to nikal chuki hai. Aapke liye kaun si date theek rahegi?",
    },
    "date_unclear": {
        "en": "Which date is that, roughly?",
        "hi": "वह लगभग कौन सी तारीख़ होगी?",
        "hi-latn": "Woh lagbhag kaun si date hogi?",
    },
    "callback_readback": {
        "en": "Sure, I'll have someone call you {date} at {time}. Have a good day.",
        "hi": "ठीक है, {date} {time} आपको कॉल आएगा। आपका दिन अच्छा रहे।",
        "hi-latn": "Theek hai, {date} {time} aapko call aayega. Aapka din achha rahe.",
    },
    "callback_window": {
        "en": "We can only call between eight in the morning and seven in the evening. Would {time} work?",
        "hi": "हम सिर्फ़ सुबह आठ से शाम सात बजे तक कॉल कर सकते हैं। क्या {time} ठीक रहेगा?",
        "hi-latn": "Hum sirf subah aath se shaam saat baje tak call kar sakte hain. Kya {time} theek rahega?",
    },
    "callback_past": {
        "en": "That time has already passed today. When else would suit you?",
        "hi": "वह समय आज निकल चुका है। और कब ठीक रहेगा?",
        "hi-latn": "Woh time aaj nikal chuka hai. Aur kab theek rahega?",
    },
    "stop_close": {
        "en": "I'm sorry for the trouble. I'll make a note not to call you again. Goodbye.",
        "hi": "परेशानी के लिए माफ़ी। मैं नोट कर लेती हूँ कि आपको दोबारा कॉल न किया जाए। नमस्ते।",
        "hi-latn": "Pareshaani ke liye maafi. Main note kar leti hoon ki aapko dobara call na kiya jaaye. Namaste.",
    },
    "abandoned_close": {
        "en": "I'll end the call now. Take care.",
        "hi": "मैं अब कॉल ख़त्म करती हूँ। अपना ध्यान रखिए।",
        "hi-latn": "Main ab call khatam karti hoon. Apna dhyan rakhiye.",
    },
    "confirm_link": {
        "en": "Just to check, shall I send the payment link to your registered number now?",
        "hi": "बस पक्का कर लूँ, क्या मैं अभी आपके registered number पर payment link भेज दूँ?",
        "hi-latn": "Bas pakka kar loon, kya main abhi aapke registered number par payment link bhej doon?",
    },
    "confirm_promise": {
        "en": "Just to check, you'll pay on {date}?",
        "hi": "बस पक्का कर लूँ, आप {date} को payment करेंगे?",
        "hi-latn": "Bas pakka kar loon, aap {date} ko payment karenge?",
    },
    "confirm_paid": {
        "en": "Just to check, you've already paid this month's EMI?",
        "hi": "बस पक्का कर लूँ, आपने इस महीने की EMI भर दी है?",
        "hi-latn": "Bas pakka kar loon, aapne is mahine ki EMI bhar di hai?",
    },
    "confirm_hardship": {
        "en": "Would it help if someone from our team called you to talk through options?",
        "hi": "क्या यह ठीक रहेगा कि हमारी टीम से कोई आपको कॉल करके विकल्प समझाए?",
        "hi-latn": "Kya yeh theek rahega ki hamari team se koi aapko call karke options samjhaye?",
    },
    "confirm_dispute": {
        "en": "Just to check, you'd like our team to look into this and call you back?",
        "hi": "बस पक्का कर लूँ, आप चाहते हैं कि हमारी टीम इसे देखकर आपको कॉल करे?",
        "hi-latn": "Bas pakka kar loon, aap chahte hain ki hamari team ise dekhkar aapko call kare?",
    },
    "confirm_callback": {
        "en": "Just to check, shall someone call you on {date} at {time}?",
        "hi": "बस पक्का कर लूँ, क्या आपको {date} {time} कॉल करें?",
        "hi-latn": "Bas pakka kar loon, kya aapko {date} {time} call karein?",
    },
    "confirm_stop": {
        "en": "Just to confirm, you'd like us to stop calling you?",
        "hi": "बस पक्का कर लूँ, आप चाहते हैं कि हम आपको कॉल करना बंद कर दें?",
        "hi-latn": "Bas pakka kar loon, aap chahte hain ki hum aapko call karna band kar dein?",
    },
    "hold_ok": {
        "en": "Sure, take your time. I'll wait.",
        "hi": "जी, कोई जल्दी नहीं है। मैं लाइन पर हूँ।",
        "hi-latn": "Ji, koi jaldi nahi hai. Main line par hoon.",
    },
    "reconnect_reverify": {
        "en": "Sorry, the line dropped. Before we carry on, could you confirm your date of birth once more?",
        "hi": "माफ़ कीजिए, लाइन कट गई थी। आगे बढ़ने से पहले, क्या आप एक बार फिर अपनी जन्मतिथि बता देंगे?",
        "hi-latn": "Maaf kijiye, line kat gayi thi. Aage badhne se pehle, kya aap ek baar phir apni janam tithi bata denge?",
    },
    "silence_prompt": {
        "en": "Hello, are you still there?",
        "hi": "हेलो, क्या आप लाइन पर हैं?",
        "hi-latn": "Hello, kya aap line par hain?",
    },
    "silence_close": {
        "en": "I can't hear you, so I'll try again later. Goodbye.",
        "hi": "मुझे आपकी आवाज़ नहीं आ रही, मैं बाद में फिर कॉल करूँगी। नमस्ते।",
        "hi-latn": "Mujhe aapki awaaz nahi aa rahi, main baad mein phir call karungi. Namaste.",
    },
    "goodbye": {
        "en": "Thanks, {first_name}. Have a good day.",
        "hi": "धन्यवाद {first_name} जी, आपका दिन अच्छा रहे।",
        "hi-latn": "Dhanyavaad {first_name} ji, aapka din achha rahe.",
    },
    "wrong_number_close": {
        "en": "Sorry to bother you. I'll get the number corrected. Goodbye.",
        "hi": "परेशान करने के लिए माफ़ी। हम नंबर ठीक कर देंगे। नमस्ते।",
        "hi-latn": "Pareshaan karne ke liye maafi. Hum number theek kar denge. Namaste.",
    },
    "third_party_close_time": {
        "en": "Thank you. I'll try {first_name} again {date} at {time}. Goodbye.",
        "hi": "धन्यवाद। मैं {first_name} जी को {date} {time} फिर से कॉल करूँगी। नमस्ते।",
        "hi-latn": "Dhanyavaad. Main {first_name} ji ko {date} {time} phir se call karungi. Namaste.",
    },
    "third_party_close": {
        "en": "Thank you for your time. Goodbye.",
        "hi": "आपके समय के लिए धन्यवाद। नमस्ते।",
        "hi-latn": "Aapke time ke liye dhanyavaad. Namaste.",
    },
    "deceased_close": {
        "en": "I'm so sorry for your loss. I won't ask anything more today. Someone from our team will reach out later, in their own time. Take care.",
        "hi": "आपके नुकसान के लिए मुझे बहुत दुख है। मैं आज और कुछ नहीं पूछूँगी। हमारी टीम बाद में संपर्क करेगी। अपना ध्यान रखिए।",
        "hi-latn": "Aapke nuksaan ke liye mujhe bahut dukh hai. Main aaj aur kuch nahi poochungi. Hamari team baad mein sampark karegi. Apna dhyan rakhiye.",
    },
    "unsupported_language_close": {
        "en": "I can speak English or Hindi. I'll ask someone to call you in {language}. Goodbye.",
        "hi": "मैं अंग्रेज़ी या हिंदी में बात कर सकती हूँ। मैं किसी से {language} में आपको कॉल करने को कहूँगी। नमस्ते।",
        "hi-latn": "Main English ya Hindi mein baat kar sakti hoon. Main kisi se {language} mein aapko call karne ko kahungi. Namaste.",
    },
}

DIGIT_WORDS = {
    "en": "zero one two three four five six seven eight nine".split(),
    "hi": "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split(),
    "hi-latn": "shunya ek do teen chaar paanch chhah saat aath nau".split(),
}


def line(key: str, speech_lang: str, **values: str) -> str:
    return LINES[key][speech_lang].format(**values)


def spell_digits(digits: str, speech_lang: str) -> str:
    words = DIGIT_WORDS[speech_lang]
    return ", ".join(words[int(d)] for d in digits if d.isdigit())
