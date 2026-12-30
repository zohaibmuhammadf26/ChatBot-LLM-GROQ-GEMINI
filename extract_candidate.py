import json
import os
import sys

from dotenv import load_dotenv

from services.errors import LLMError
from services.llm_service import LLMService, create_provider

# JSON mode only guarantees valid JSON. It does not know which fields we want,
# so we describe them here. The word "JSON" must also appear in the prompt.
SYSTEM_PROMPT = """
Extract candidate information from the user's text.
Reply with a JSON object containing exactly these fields:

{
    "candidate_name": string or null,
    "skills": list of strings,
    "experience_years": number or null,
    "recommended_role": string or null
}

Only list skills that are mentioned in the text. Do not invent any.
Use null when the information is missing.
For recommended_role, suggest the job that best fits the skills.
"""


def extract_candidate(llm: LLMService, text: str) -> dict:
    """Turn a text about a candidate into structured data."""

    return llm.generate_json(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
    )


if __name__ == "__main__":
    load_dotenv()
    provider = create_provider(os.getenv("LLM_PROVIDER", "groq"))

    try:
        candidate = extract_candidate(
            LLMService(provider),
            '''I am Zohaib Khan and I have worked as Full Stack Mobile Application developer for last 10 years and looking for AI Engineer role
My Technical Stack:
* AI-assisted and agentic development - AntiGravity, Copilot, Claude, Cursor and Codex  
* Flutter Application Development - Dart, VS code/Android Studio
* iOS Application Development  - Swift/Obj C, Xcode
* Android Application Development - Kotlin/Java, Android Studio
* Ionic Apps Development - typeScript/Angular, VS Code
* React Native Mobile Application Development 
* Core Php & Database Management
* Git

Flutter Application Development:
I have completed many projects in Flutter framework using Dart. Worked on multi-languages, REST APIs, maps, animations, user friendly interfaces and cross communication ... of Flutter with native projects.
I have used various architectures like MVC / MVVM / Clean Architecture, Riverpod (and its variants), Redux, GetX, Bloc / Cubit.

iOS App development:
I am expert in iOS applications development and have completed many projects one of those is "My Handy Butler" which is being used
in canada and USA for requesting services through App.
In iOS, I have worked on OCR,Firebase,MapKit,UIView Animation,spriteKit,faceID login, Socket programming,PDF Kit, LazyPdf Kit,Swift UI, QR code,Push Notifications,Apple pay,Postgres, touch to Draw, Multiple languages,CoreData,SQlite,Video Streaming, OneSignal, payment apis(STRIPE,PAYPAL,Skrill etc)/ Comos/JSON parsing/ facebook/linkedin and google plus sdk/maps/places/Directional, Alamofire/SwiftyJSON/Kingfisher and many more.Patterns used are MCV, MVVM, VIPER, MVP and Security Mechanism Base64.

Android App Development:
There I have worked on Android SDK,Interface Protocols and Standards, Volley, Google Maps API, JSON, Yahoo Weather API,
Database Management Library, Web Services ,Social Networks API’s, Video streaming, text audio video chatting(Like whats app),
design Patterns,GUI designing,Fragments, View Pager, SQLite, MySQL,Source Controls Subversion (SVN), Git, Push-notification, paypal integration,skrill and Stripe gateways to apps.

Ionic App Development:
Worked on Cordova, Capacitor, Angular, TypeScript,SQLite, Payment Gateways, Videos streaming, multi-languages, REST APIs...


Regards 
Zohaib Khan
Full Stack Mobile Application Developer | Exceeds
+923139374662 - WhatsApp
+923499368507
'''
        )
    except LLMError as error:
        # Print the message and stop, instead of showing a long traceback
        sys.exit(str(error))

    # json.dumps() turns the dictionary back into nicely formatted text
    print(json.dumps(candidate, indent=4, ensure_ascii=False))

    # It is a real dictionary, so we can use each field in our code
    print("Name:", candidate.get("candidate_name"))
    print("Skills:", candidate.get("skills"))
