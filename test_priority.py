from xgb_urgency_classifier import XGBUrgencyClassifier

clf = XGBUrgencyClassifier()

while True:
    text = input("พิมพ์ปัญหา (หรือ q เพื่อออก): ")
    if text.lower() == "q":
        break

    result = clf.classify(text)
    print("ระดับ:", result["level"], f"~{result['score']:.1f}%")
    print()
