# test_website_agent.py

import json
from agents.website_agent import WebsiteAgent

agent = WebsiteAgent()

crisismmd_examples = [
    {
        "event_name": "hurricane_harvey",
        "tweet_text": ".@Lendio has a great event tomorrow for both #BYU and #Utah fans to support Hurricane Harvey relief. https://t.co/nL2ZzKEIfy",
        "image_path": "data_image/hurricane_harvey/8_9_2017/905952332923338752_0.jpg",
        "label": 6
    },
    {
        "event_name": "mexico_earthquake",
        "tweet_text": "Now @ReposadoBar also Carlo surf band at 8pm #pwyc #MexicoEarthquake #fund https://t.co/up1lkfiUXf",
        "image_path": None,
        "label": 4
    },
    {
        "event_name": "mexico_earthquake",
        "tweet_text": "Earthquake in Mexico rocks PH Embassy, no Filipino casualty https://t.co/uchLzo8Zs8 https://t.co/Y8sRCGLNTP",
        "image_path": "data_image/mexico_earthquake/21_9_2017/910700764808564736_0.jpg",
        "label": 1
    },
    {
        "event_name": "hurricane_maria",
        "tweet_text": "Guaynabo resident Efrain Diaz stands by a bridge washed out by rains carrying debris from Hurricane Maria. (CNN) https://t.co/M3aSh8qocx",
        "image_path": "data_image/hurricane_maria/7_11_2017/927758858776465408_0.jpg",
        "label": 1
    },
    {
        "event_name": "hurricane_harvey",
        "tweet_text": "After Harvey, Irma Leaves Its Own Trail of Destruction https://t.co/iOuBouqatw #metals https://t.co/cBdOnn1wz5",
        "image_path": "data_image/hurricane_harvey/12_9_2017/907654309587779584_0.jpg",
        "label": 5
    }
]

results = []
for i, ex in enumerate(crisismmd_examples, start=1):
    event_name = ex['event_name']
    tweet_text = ex['tweet_text']
    image_path = ex['image_path']
    expected_label = ex['label']

    agent_prediction = agent.predict(tweet_text, image_path)

    results.append({
        "example": i,
        "event_name": event_name,
        "tweet_text": tweet_text,
        "image_path": image_path,
        "expected_label": expected_label,
        "agent_prediction": agent_prediction
    })

with open("website_agent_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("✅ Website agent test completed. Results saved in website_agent_results.json")
