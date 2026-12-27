import joblib, streamlit as st

model = joblib.load("model.joblib")
scam = list(model.classes_).index("scam")
score = lambda t: model.predict_proba([t])[0][scam]

TYPES = {"KYC": ["kyc", "pan"], "Lottery": ["lottery", "prize", "inaam"],
         "Job": ["job", "naukri", "salary"],
         "Electricity": ["bijli", "bill"], "UPI": ["upi", "cashback"]}

st.title("Hinglish Scam Detector")
msg = st.text_area("Paste a message")
if st.button("Check") and msg.strip():
    p = score(msg)
    st.metric("Scam score", f"{p:.0%}")
    if p >= 0.5:
        st.error("Looks like a scam. Don't click links or share your OTP or PIN.")
        words = msg.split()
        kinds = [k for k, v in TYPES.items() if any(w in msg.lower() for w in v)]
        st.write("Possible type:", ", ".join(kinds) or "Other")
        impact = {w: p - score(" ".join(words[:i] + words[i+1:]))
                  for i, w in enumerate(words)}
        top = sorted(impact, key=impact.get, reverse=True)[:5]
        st.write("Words that raised the score:", ", ".join(w for w in top if impact[w] > 0))
    else:
        st.success("No strong scam signs, but still verify before acting.")