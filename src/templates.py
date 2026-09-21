"""
Domain-labelled, slot-templated, parallel-across-7-languages sentence bank.

Each template's ``text`` dict holds the *same* sentence realised in all seven
languages with identical slot placeholders (e.g. ``{AMOUNT}``). Filling the
same slot-value combination into every language line yields genuine parallel
sentences -- this is what lets the synthetic corpus double as:
  * labelled data for text classification (the template's domain),
  * labelled data for language identification (the language key),
  * a reference parallel corpus for machine translation,
  * (later, Phase II) entity-span training data, since each slot maps to a
    known ENTITY_TYPES via lexicon.SLOT_TO_ENTITY.

4 templates x 8 domains = 32 templates x 7 languages = 224 authored sentences,
each instantiated with up to 6 index-aligned slot fillers -> ~1300 base rows
before noise augmentation.
"""

from __future__ import annotations

TEMPLATES: dict[str, list[dict]] = {
    "wages": [
        {
            "id": "wages_1", "slots": ["EMPLOYER", "AMOUNT", "DURATION"],
            "text": {
                "en": "My employer {EMPLOYER} has not paid my wages of {AMOUNT} rupees for {DURATION}.",
                "hi": "मेरे मालिक {EMPLOYER} ने {DURATION} से मेरी {AMOUNT} रुपये मजदूरी नहीं दी है।",
                "bn": "আমার মালিক {EMPLOYER} {DURATION} ধরে আমার {AMOUNT} টাকা মজুরি দেয়নি।",
                "or": "ମୋର ମାଲିକ {EMPLOYER} {DURATION} ଧରି ମୋର {AMOUNT} ଟଙ୍କା ମଜୁରି ଦେଇନାହାନ୍ତି।",
                "mr": "माझ्या मालक {EMPLOYER} यांनी {DURATION} पासून माझी {AMOUNT} रुपये मजुरी दिलेली नाही.",
                "ta": "எனது முதலாளி {EMPLOYER} {DURATION} ஆக எனக்கு {AMOUNT} ரூபாய் சம்பளம் தரவில்லை.",
                "te": "నా యజమాని {EMPLOYER} {DURATION} నుండి నా {AMOUNT} రూపాయల వేతనం ఇవ్వలేదు.",
            },
        },
        {
            "id": "wages_2", "slots": ["AMOUNT"],
            "text": {
                "en": "The contractor is paying me only {AMOUNT} rupees which is less than the minimum wage.",
                "hi": "ठेकेदार मुझे केवल {AMOUNT} रुपये दे रहा है जो न्यूनतम मजदूरी से कम है।",
                "bn": "ঠিকাদার আমাকে মাত্র {AMOUNT} টাকা দিচ্ছে যা ন্যূনতম মজুরির চেয়ে কম।",
                "or": "ଠିକାଦାର ମୋତେ କେବଳ {AMOUNT} ଟଙ୍କା ଦେଉଛନ୍ତି ଯାହା ସର୍ବନିମ୍ନ ମଜୁରିଠାରୁ କମ୍।",
                "mr": "ठेकेदार मला फक्त {AMOUNT} रुपये देत आहे जे किमान वेतनापेक्षा कमी आहे.",
                "ta": "ஒப்பந்ததாரர் எனக்கு {AMOUNT} ரூபாய் மட்டும் தருகிறார், இது குறைந்தபட்ச ஊதியத்தை விட குறைவு.",
                "te": "కాంట్రాక్టర్ నాకు {AMOUNT} రూపాయలు మాత్రమే ఇస్తున్నాడు, ఇది కనీస వేతనం కంటే తక్కువ.",
            },
        },
        {
            "id": "wages_3", "slots": ["TRADE", "AMOUNT"],
            "text": {
                "en": "I work as a {TRADE} but my employer deducted {AMOUNT} rupees from my salary without any reason.",
                "hi": "मैं एक {TRADE} के रूप में काम करता हूँ लेकिन मेरे मालिक ने बिना किसी कारण मेरी तनख्वाह से {AMOUNT} रुपये काट लिए।",
                "bn": "আমি একজন {TRADE} হিসেবে কাজ করি কিন্তু আমার মালিক কোনো কারণ ছাড়াই আমার বেতন থেকে {AMOUNT} টাকা কেটে নিয়েছে।",
                "or": "ମୁଁ ଜଣେ {TRADE} ଭାବରେ କାମ କରେ, କିନ୍ତୁ ମୋର ମାଲିକ କୌଣସି କାରଣ ବିନା ମୋର ଦରମାରୁ {AMOUNT} ଟଙ୍କା କାଟି ନେଇଛନ୍ତି।",
                "mr": "मी {TRADE} म्हणून काम करतो पण माझ्या मालकाने विनाकारण माझ्या पगारातून {AMOUNT} रुपये कापले.",
                "ta": "நான் {TRADE} ஆக வேலை செய்கிறேன், ஆனால் என் முதலாளி எந்த காரணமும் இல்லாமல் என் சம்பளத்தில் இருந்து {AMOUNT} ரூபாய் கழித்துவிட்டார்.",
                "te": "నేను {TRADE} గా పని చేస్తున్నాను, కానీ నా యజమాని ఎలాంటి కారణం లేకుండా నా జీతం నుండి {AMOUNT} రూపాయలు తీసివేశారు.",
            },
        },
        {
            "id": "wages_4", "slots": ["DURATION"],
            "text": {
                "en": "I worked overtime for {DURATION} but was not paid extra money.",
                "hi": "मैंने {DURATION} तक ओवरटाइम काम किया लेकिन मुझे अतिरिक्त पैसा नहीं मिला।",
                "bn": "আমি {DURATION} ধরে ওভারটাইম কাজ করেছি কিন্তু অতিরিক্ত টাকা পাইনি।",
                "or": "ମୁଁ {DURATION} ପର୍ଯ୍ୟନ୍ତ ଓଭରଟାଇମ୍ କାମ କରିଛି କିନ୍ତୁ ଅତିରିକ୍ତ ଟଙ୍କା ପାଇନାହିଁ।",
                "mr": "मी {DURATION} ओव्हरटाईम काम केले पण मला जास्तीचे पैसे मिळाले नाहीत.",
                "ta": "நான் {DURATION} கூடுதல் நேரம் வேலை செய்தேன், ஆனால் கூடுதல் பணம் தரவில்லை.",
                "te": "నేను {DURATION} ఓవర్‌టైమ్ పని చేశాను, కానీ అదనపు డబ్బు ఇవ్వలేదు.",
            },
        },
    ],
    "employment": [
        {
            "id": "employment_1", "slots": ["TRADE", "PLACE"],
            "text": {
                "en": "I am looking for work as a {TRADE} in {PLACE}.",
                "hi": "मैं {PLACE} में {TRADE} के रूप में काम खोज रहा हूँ।",
                "bn": "আমি {PLACE} এ {TRADE} হিসেবে কাজ খুঁজছি।",
                "or": "ମୁଁ {PLACE} ରେ {TRADE} ଭାବରେ କାମ ଖୋଜୁଛି।",
                "mr": "मी {PLACE} मध्ये {TRADE} म्हणून काम शोधत आहे.",
                "ta": "நான் {PLACE} இல் {TRADE} ஆக வேலை தேடுகிறேன்.",
                "te": "నేను {PLACE} లో {TRADE} గా పని వెతుకుతున్నాను.",
            },
        },
        {
            "id": "employment_2", "slots": ["EMPLOYER"],
            "text": {
                "en": "The company {EMPLOYER} did not give me a written contract before hiring me.",
                "hi": "कंपनी {EMPLOYER} ने मुझे काम पर रखने से पहले लिखित अनुबंध नहीं दिया।",
                "bn": "কোম্পানি {EMPLOYER} আমাকে নিয়োগ দেওয়ার আগে লিখিত চুক্তি দেয়নি।",
                "or": "କମ୍ପାନୀ {EMPLOYER} ମୋତେ ନିଯୁକ୍ତ କରିବା ପୂର୍ବରୁ ଲିଖିତ ଚୁକ୍ତିନାମା ଦେଇନଥିଲେ।",
                "mr": "कंपनी {EMPLOYER} ने मला कामावर घेण्यापूर्वी लिखित करार दिला नाही.",
                "ta": "{EMPLOYER} நிறுவனம் என்னை பணியில் அமர்த்தும் முன் எழுத்துப்பூர்வ ஒப்பந்தம் தரவில்லை.",
                "te": "{EMPLOYER} కంపెనీ నన్ను నియమించే ముందు లిఖితపూర్వక ఒప్పందం ఇవ్వలేదు.",
            },
        },
        {
            "id": "employment_3", "slots": ["DOC"],
            "text": {
                "en": "I need help to register for a {DOC} to get formal employment.",
                "hi": "मुझे औपचारिक रोजगार पाने के लिए {DOC} बनवाने में मदद चाहिए।",
                "bn": "আনুষ্ঠানিক কর্মসংস্থান পেতে আমার {DOC} তৈরি করতে সাহায্য প্রয়োজন।",
                "or": "ମୋତେ ଆନୁଷ୍ଠାନିକ ନିଯୁକ୍ତି ପାଇବା ପାଇଁ {DOC} ପ୍ରସ୍ତୁତ କରିବାରେ ସାହାଯ୍ୟ ଆବଶ୍ୟକ।",
                "mr": "मला औपचारिक रोजगार मिळवण्यासाठी {DOC} बनवण्यासाठी मदत हवी आहे.",
                "ta": "முறையான வேலைவாய்ப்பு பெற {DOC} பதிவு செய்ய எனக்கு உதவி தேவை.",
                "te": "నాకు అధికారిక ఉద్యోగం పొందడానికి {DOC} నమోదు చేసుకోవడానికి సహాయం అవసరం.",
            },
        },
        {
            "id": "employment_4", "slots": ["EMPLOYER", "DURATION"],
            "text": {
                "en": "I was terminated by {EMPLOYER} after {DURATION} without any notice.",
                "hi": "{DURATION} बाद {EMPLOYER} ने मुझे बिना किसी सूचना के नौकरी से निकाल दिया।",
                "bn": "{DURATION} পরে {EMPLOYER} আমাকে কোনো নোটিশ ছাড়াই চাকরি থেকে বের করে দিয়েছে।",
                "or": "{DURATION} ପରେ {EMPLOYER} ମୋତେ କୌଣସି ସୂଚନା ବିନା ଚାକିରିରୁ ବାହାର କରିଦେଲେ।",
                "mr": "{DURATION} नंतर {EMPLOYER} ने मला कोणतीही सूचना न देता कामावरून काढले.",
                "ta": "{DURATION} கழித்து {EMPLOYER} எந்த அறிவிப்பும் இல்லாமல் என்னை வேலையிலிருந்து நீக்கிவிட்டார்.",
                "te": "{DURATION} తర్వాత {EMPLOYER} ఎలాంటి నోటీసు ఇవ్వకుండా నన్ను ఉద్యోగం నుండి తీసివేసారు.",
            },
        },
    ],
    "healthcare": [
        {
            "id": "healthcare_1", "slots": ["PLACE"],
            "text": {
                "en": "I am sick and need to find a government hospital in {PLACE}.",
                "hi": "मैं बीमार हूँ और मुझे {PLACE} में सरकारी अस्पताल ढूंढना है।",
                "bn": "আমি অসুস্থ এবং {PLACE} এ একটি সরকারি হাসপাতাল খুঁজতে চাই।",
                "or": "ମୁଁ ଅସୁସ୍ଥ ଅଛି ଏବଂ {PLACE} ରେ ଏକ ସରକାରୀ ଡାକ୍ତରଖାନା ଖୋଜିବାକୁ ଚାହୁଁଛି।",
                "mr": "मी आजारी आहे आणि मला {PLACE} मध्ये सरकारी रुग्णालय शोधायचे आहे.",
                "ta": "நான் உடல்நலமில்லாமல் இருக்கிறேன், {PLACE} இல் அரசு மருத்துவமனை தேட வேண்டும்.",
                "te": "నేను అనారోగ్యంతో ఉన్నాను, {PLACE} లో ప్రభుత్వ ఆసుపత్రిని కనుగొనాలి.",
            },
        },
        {
            "id": "healthcare_2", "slots": ["SCHEME"],
            "text": {
                "en": "How can I use my {SCHEME} card to get free treatment?",
                "hi": "मैं मुफ्त इलाज पाने के लिए अपने {SCHEME} कार्ड का उपयोग कैसे कर सकता हूँ?",
                "bn": "আমি বিনামূল্যে চিকিৎসা পেতে আমার {SCHEME} কার্ড কীভাবে ব্যবহার করতে পারি?",
                "or": "ମୁଁ ଅଣନେଇ ଚିକିତ୍ସା ପାଇବାକୁ ମୋର {SCHEME} କାର୍ଡ କିପରି ବ୍ୟବହାର କରିପାରିବି?",
                "mr": "मी मोफत उपचार मिळवण्यासाठी माझे {SCHEME} कार्ड कसे वापरू शकतो?",
                "ta": "இலவச சிகிச்சை பெற எனது {SCHEME} அட்டையை நான் எப்படி பயன்படுத்தலாம்?",
                "te": "ఉచిత చికిత్స పొందడానికి నా {SCHEME} కార్డును నేను ఎలా ఉపయోగించగలను?",
            },
        },
        {
            "id": "healthcare_3", "slots": ["DURATION"],
            "text": {
                "en": "My wife is pregnant and needs maternity care for the next {DURATION}.",
                "hi": "मेरी पत्नी गर्भवती है और उसे अगले {DURATION} तक प्रसव देखभाल चाहिए।",
                "bn": "আমার স্ত্রী গর্ভবতী এবং তার পরবর্তী {DURATION} ধরে প্রসূতি সেবা প্রয়োজন।",
                "or": "ମୋର ପତ୍ନୀ ଗର୍ଭବତୀ ଏବଂ ତାଙ୍କୁ ଆସନ୍ତା {DURATION} ପର୍ଯ୍ୟନ୍ତ ପ୍ରସୂତି ସେବା ଆବଶ୍ୟକ।",
                "mr": "माझी पत्नी गर्भवती आहे आणि तिला पुढील {DURATION} प्रसूती काळजीची गरज आहे.",
                "ta": "என் மனைவி கர்ப்பமாக இருக்கிறார், அடுத்த {DURATION} க்கு பிரசவ பராமரிப்பு தேவை.",
                "te": "నా భార్య గర్భవతి, ఆమెకు వచ్చే {DURATION} ప్రసూతి సంరక్షణ అవసరం.",
            },
        },
        {
            "id": "healthcare_4", "slots": ["EMPLOYER"],
            "text": {
                "en": "I got injured at work and {EMPLOYER} refused to pay for my medicines.",
                "hi": "मुझे काम पर चोट लगी और {EMPLOYER} ने मेरी दवाइयों का पैसा देने से मना कर दिया।",
                "bn": "আমি কাজে আঘাত পেয়েছি এবং {EMPLOYER} আমার ওষুধের টাকা দিতে অস্বীকার করেছে।",
                "or": "ମୁଁ କାମରେ ଆଘାତ ପାଇଛି ଏବଂ {EMPLOYER} ମୋର ଔଷଧ ପାଇଁ ଟଙ୍କା ଦେବାକୁ ମନା କରିଦେଲେ।",
                "mr": "मला कामावर दुखापत झाली आणि {EMPLOYER} ने माझ्या औषधांचे पैसे देण्यास नकार दिला.",
                "ta": "நான் வேலையில் காயமடைந்தேன், {EMPLOYER} எனது மருந்துகளுக்கு பணம் தர மறுத்தார்.",
                "te": "నాకు పనిలో గాయం అయింది, {EMPLOYER} నా మందుల కోసం డబ్బు ఇవ్వడానికి నిరాకరించారు.",
            },
        },
    ],
    "housing": [
        {
            "id": "housing_1", "slots": ["AMOUNT"],
            "text": {
                "en": "My landlord is asking for {AMOUNT} rupees as deposit which I cannot afford.",
                "hi": "मेरा मकान मालिक जमा राशि के रूप में {AMOUNT} रुपये मांग रहा है जो मैं नहीं दे सकता।",
                "bn": "আমার বাড়িওয়ালা জমা হিসেবে {AMOUNT} টাকা চাইছে যা আমি দিতে পারছি না।",
                "or": "ମୋର ମାଲିକ ଜାମାନତ ଭାବରେ {AMOUNT} ଟଙ୍କା ମାଗୁଛନ୍ତି ଯାହା ମୁଁ ଦେଇ ପାରିବି ନାହିଁ।",
                "mr": "माझा घरमालक अनामत रक्कम म्हणून {AMOUNT} रुपये मागत आहे जे मी देऊ शकत नाही.",
                "ta": "எனது வீட்டுக்காரர் வைப்புத்தொகையாக {AMOUNT} ரூபாய் கேட்கிறார், அதை என்னால் தர முடியாது.",
                "te": "నా ఇంటి యజమాని డిపాజిట్‌గా {AMOUNT} రూపాయలు అడుగుతున్నారు, అది నేను ఇవ్వలేను.",
            },
        },
        {
            "id": "housing_2", "slots": ["PLACE"],
            "text": {
                "en": "There is no clean water or toilet in the labour camp at {PLACE}.",
                "hi": "{PLACE} के लेबर कैंप में साफ पानी या शौचालय नहीं है।",
                "bn": "{PLACE} এর লেবার ক্যাম্পে পরিষ্কার পানি বা টয়লেট নেই।",
                "or": "{PLACE} ର ଶ୍ରମିକ କ୍ୟାମ୍ପରେ ସଫା ପାଣି ବା ଶୌଚାଳୟ ନାହିଁ।",
                "mr": "{PLACE} येथील लेबर कॅम्पमध्ये स्वच्छ पाणी किंवा शौचालय नाही.",
                "ta": "{PLACE} இல் உள்ள தொழிலாளர் முகாமில் சுத்தமான தண்ணீர் அல்லது கழிப்பறை இல்லை.",
                "te": "{PLACE} లోని లేబర్ క్యాంప్‌లో శుభ్రమైన నీరు లేదా మరుగుదొడ్డి లేదు.",
            },
        },
        {
            "id": "housing_3", "slots": ["DURATION"],
            "text": {
                "en": "My employer is threatening to evict me from the worker shelter within {DURATION}.",
                "hi": "मेरा मालिक {DURATION} के भीतर मुझे मजदूर आश्रय से बेदखल करने की धमकी दे रहा है।",
                "bn": "আমার মালিক {DURATION} এর মধ্যে আমাকে শ্রমিক আশ্রয় থেকে উচ্ছেদ করার হুমকি দিচ্ছে।",
                "or": "ମୋର ମାଲିକ {DURATION} ମଧ୍ୟରେ ମୋତେ ଶ୍ରମିକ ଆଶ୍ରୟସ୍ଥଳୀରୁ ବାହାର କରିଦେବାକୁ ଧମକ ଦେଉଛନ୍ତି।",
                "mr": "माझा मालक {DURATION} च्या आत मला कामगार निवासातून बाहेर काढण्याची धमकी देत आहे.",
                "ta": "என் முதலாளி {DURATION} க்குள் தொழிலாளர் தங்குமிடத்தில் இருந்து என்னை வெளியேற்ற மிரட்டுகிறார்.",
                "te": "నా యజమాని {DURATION} లో నన్ను కార్మిక నివాసం నుండి తొలగిస్తానని బెదిరిస్తున్నారు.",
            },
        },
        {
            "id": "housing_4", "slots": ["EMPLOYER"],
            "text": {
                "en": "{EMPLOYER} charges very high rent for a small room shared by many workers.",
                "hi": "{EMPLOYER} कई मजदूरों द्वारा साझा किए गए एक छोटे कमरे के लिए बहुत ऊंचा किराया लेता है।",
                "bn": "{EMPLOYER} অনেক শ্রমিকের ভাগে থাকা একটি ছোট ঘরের জন্য অনেক বেশি ভাড়া নেয়।",
                "or": "{EMPLOYER} ଅନେକ ଶ୍ରମିକ ମିଶି ରହୁଥିବା ଏକ ଛୋଟ କୋଠରୀ ପାଇଁ ବହୁତ ଅଧିକ ଭଡ଼ା ନେଉଛନ୍ତି।",
                "mr": "{EMPLOYER} अनेक कामगार एकत्र राहत असलेल्या लहान खोलीसाठी खूप जास्त भाडे घेतो.",
                "ta": "பல தொழிலாளர்கள் பகிர்ந்து கொள்ளும் ஒரு சிறிய அறைக்கு {EMPLOYER} அதிக வாடகை வசூலிக்கிறார்.",
                "te": "చాలా మంది కార్మికులు కలిసి ఉండే చిన్న గదికి {EMPLOYER} చాలా ఎక్కువ అద్దె వసూలు చేస్తున్నారు.",
            },
        },
    ],
    "legal_aid": [
        {
            "id": "legal_aid_1", "slots": ["DOC"],
            "text": {
                "en": "An agent took away my {DOC} and is not returning it.",
                "hi": "एक एजेंट ने मेरा {DOC} ले लिया और वापस नहीं कर रहा है।",
                "bn": "একজন এজেন্ট আমার {DOC} নিয়ে গেছে এবং ফেরত দিচ্ছে না।",
                "or": "ଜଣେ ଏଜେଣ୍ଟ ମୋର {DOC} ନେଇଗଲେ ଏବଂ ଫେରାଉ ନାହାନ୍ତି।",
                "mr": "एका एजंटने माझे {DOC} घेतले आणि परत करत नाही.",
                "ta": "ஒரு முகவர் எனது {DOC} ஐ எடுத்துக் கொண்டு திரும்பத் தரவில்லை.",
                "te": "ఒక ఏజెంట్ నా {DOC} ను తీసుకొని తిరిగి ఇవ్వడం లేదు.",
            },
        },
        {
            "id": "legal_aid_2", "slots": ["AMOUNT"],
            "text": {
                "en": "I was cheated by an agent who took {AMOUNT} rupees promising me a job.",
                "hi": "एक एजेंट ने नौकरी दिलाने का वादा करके मुझसे {AMOUNT} रुपये ठग लिए।",
                "bn": "একজন এজেন্ট চাকরি দেওয়ার প্রতিশ্রুতি দিয়ে আমার কাছ থেকে {AMOUNT} টাকা প্রতারণা করে নিয়েছে।",
                "or": "ଜଣେ ଏଜେଣ୍ଟ ଚାକିରି ଦେବାର ପ୍ରତିଶ୍ରୁତି ଦେଇ ମୋଠାରୁ {AMOUNT} ଟଙ୍କା ଠକିନେଲେ।",
                "mr": "एका एजंटने नोकरी देण्याचे आश्वासन देऊन माझ्याकडून {AMOUNT} रुपये फसवून घेतले.",
                "ta": "ஒரு முகவர் வேலை தருவதாக உறுதியளித்து என்னிடமிருந்து {AMOUNT} ரூபாய் ஏமாற்றி எடுத்தார்.",
                "te": "ఒక ఏజెంట్ ఉద్యోగం ఇస్తానని చెప్పి నా నుండి {AMOUNT} రూపాయలు మోసం చేసి తీసుకున్నాడు.",
            },
        },
        {
            "id": "legal_aid_3", "slots": ["PLACE"],
            "text": {
                "en": "I want to file a police complaint in {PLACE} against my contractor.",
                "hi": "मैं {PLACE} में अपने ठेकेदार के खिलाफ पुलिस शिकायत दर्ज करना चाहता हूँ।",
                "bn": "আমি {PLACE} এ আমার ঠিকাদারের বিরুদ্ধে পুলিশে অভিযোগ করতে চাই।",
                "or": "ମୁଁ {PLACE} ରେ ମୋର ଠିକାଦାର ବିରୁଦ୍ଧରେ ପୋଲିସ୍ ଫରିଆଦ କରିବାକୁ ଚାହେଁ।",
                "mr": "मला {PLACE} मध्ये माझ्या ठेकेदाराविरुद्ध पोलिस तक्रार दाखल करायची आहे.",
                "ta": "நான் {PLACE} இல் என் ஒப்பந்ததாரருக்கு எதிராக போலீஸ் புகார் தாக்கல் செய்ய விரும்புகிறேன்.",
                "te": "నేను {PLACE} లో నా కాంట్రాక్టర్‌పై పోలీసు ఫిర్యాదు చేయాలనుకుంటున్నాను.",
            },
        },
        {
            "id": "legal_aid_4", "slots": ["EMPLOYER", "DURATION"],
            "text": {
                "en": "I have been waiting for {DURATION} for the labour court case against {EMPLOYER}.",
                "hi": "मैं {EMPLOYER} के खिलाफ लेबर कोर्ट के मामले के लिए {DURATION} से इंतजार कर रहा हूँ।",
                "bn": "আমি {EMPLOYER} এর বিরুদ্ধে শ্রম আদালতের মামলার জন্য {DURATION} ধরে অপেক্ষা করছি।",
                "or": "ମୁଁ {EMPLOYER} ବିରୁଦ୍ଧରେ ଶ୍ରମ ନ୍ୟାୟାଲୟ ମାମଲା ପାଇଁ {DURATION} ଧରି ଅପେକ୍ଷା କରୁଛି।",
                "mr": "मी {EMPLOYER} विरुद्ध कामगार न्यायालयाच्या प्रकरणासाठी {DURATION} पासून वाट पाहत आहे.",
                "ta": "நான் {EMPLOYER} க்கு எதிரான தொழிலாளர் நீதிமன்ற வழக்கிற்காக {DURATION} காத்திருக்கிறேன்.",
                "te": "నేను {EMPLOYER} పై లేబర్ కోర్టు కేసు కోసం {DURATION} నుండి వేచి ఉన్నాను.",
            },
        },
    ],
    "govt_schemes": [
        {
            "id": "govt_schemes_1", "slots": ["SCHEME"],
            "text": {
                "en": "How do I apply for the {SCHEME} scheme as a migrant worker?",
                "hi": "एक प्रवासी मजदूर के रूप में मैं {SCHEME} योजना के लिए आवेदन कैसे करूं?",
                "bn": "একজন পরিযায়ী শ্রমিক হিসেবে আমি কীভাবে {SCHEME} প্রকল্পের জন্য আবেদন করব?",
                "or": "ଜଣେ ପ୍ରବାସୀ ଶ୍ରମିକ ଭାବରେ ମୁଁ {SCHEME} ଯୋଜନା ପାଇଁ କିପରି ଆବେଦନ କରିବି?",
                "mr": "स्थलांतरित कामगार म्हणून मी {SCHEME} योजनेसाठी अर्ज कसा करू?",
                "ta": "ஒரு புலம்பெயர் தொழிலாளியாக நான் {SCHEME} திட்டத்திற்கு எப்படி விண்ணப்பிக்கலாம்?",
                "te": "వలస కార్మికుడిగా నేను {SCHEME} పథకానికి ఎలా దరఖాస్తు చేయాలి?",
            },
        },
        {
            "id": "govt_schemes_2", "slots": ["PLACE"],
            "text": {
                "en": "Can I use my ration card from my home state to get food in {PLACE}?",
                "hi": "क्या मैं {PLACE} में भोजन पाने के लिए अपने गृह राज्य के राशन कार्ड का उपयोग कर सकता हूँ?",
                "bn": "আমি কি {PLACE} এ খাবার পেতে আমার নিজ রাজ্যের রেশন কার্ড ব্যবহার করতে পারি?",
                "or": "ମୁଁ {PLACE} ରେ ଖାଦ୍ୟ ପାଇବାକୁ ମୋର ମୂଳ ରାଜ୍ୟର ରାସନ କାର୍ଡ ବ୍ୟବହାର କରିପାରିବି କି?",
                "mr": "मी {PLACE} मध्ये अन्न मिळवण्यासाठी माझ्या मूळ राज्याचे रेशन कार्ड वापरू शकतो का?",
                "ta": "நான் {PLACE} இல் உணவு பெற எனது சொந்த மாநிலத்தின் ரேஷன் அட்டையை பயன்படுத்தலாமா?",
                "te": "నేను {PLACE} లో ఆహారం పొందడానికి నా స్వరాష్ట్రం రేషన్ కార్డును ఉపయోగించవచ్చా?",
            },
        },
        {
            "id": "govt_schemes_3", "slots": ["DOC"],
            "text": {
                "en": "I lost my {DOC} and need to know how to get a new one.",
                "hi": "मेरा {DOC} खो गया है और मुझे नया कैसे बनाना है यह जानना है।",
                "bn": "আমার {DOC} হারিয়ে গেছে এবং নতুনটি কীভাবে পাব তা জানা প্রয়োজন।",
                "or": "ମୋର {DOC} ହଜିଗଲା ଏବଂ ମୁଁ ନୂଆ ପାଇବାର ଉପାୟ ଜାଣିବାକୁ ଚାହେଁ।",
                "mr": "माझे {DOC} हरवले आहे आणि नवीन कसे मिळवायचे हे मला जाणून घ्यायचे आहे.",
                "ta": "எனது {DOC} தொலைந்துவிட்டது, புதியதை எப்படி பெறுவது என்று தெரிந்துகொள்ள வேண்டும்.",
                "te": "నా {DOC} పోయింది, కొత్తది ఎలా పొందాలో తెలుసుకోవాలి.",
            },
        },
        {
            "id": "govt_schemes_4", "slots": ["AMOUNT"],
            "text": {
                "en": "I want to know if I am eligible for a pension of {AMOUNT} rupees per month.",
                "hi": "मुझे जानना है कि क्या मैं प्रति माह {AMOUNT} रुपये की पेंशन के लिए योग्य हूं।",
                "bn": "আমি জানতে চাই আমি মাসে {AMOUNT} টাকা পেনশনের জন্য যোগ্য কিনা।",
                "or": "ମୁଁ ଜାଣିବାକୁ ଚାହେଁ ଯେ ମୁଁ ମାସିକ {AMOUNT} ଟଙ୍କା ପେନସନ ପାଇଁ ଯୋଗ୍ୟ କି ନାହିଁ।",
                "mr": "मला हे जाणून घ्यायचे आहे की मी दरमहा {AMOUNT} रुपये पेन्शनसाठी पात्र आहे का.",
                "ta": "மாதம் {AMOUNT} ரூபாய் ஓய்வூதியத்திற்கு நான் தகுதியானவரா என்று அறிய விரும்புகிறேன்.",
                "te": "నెలకు {AMOUNT} రూపాయల పెన్షన్‌కు నేను అర్హుడనా అని తెలుసుకోవాలి.",
            },
        },
    ],
    "transport": [
        {
            "id": "transport_1", "slots": ["PLACE"],
            "text": {
                "en": "I need a cheap way to travel from here to {PLACE} for the festival.",
                "hi": "मुझे त्योहार के लिए यहां से {PLACE} तक जाने का सस्ता तरीका चाहिए।",
                "bn": "উৎসবের জন্য আমার এখান থেকে {PLACE} যাওয়ার সস্তা উপায় দরকার।",
                "or": "ମୋତେ ପର୍ବ ପାଇଁ ଏଠାରୁ {PLACE} ଯିବାର ସୁଲଭ ଉପାୟ ଆବଶ୍ୟକ।",
                "mr": "मला सणासाठी येथून {PLACE} ला जाण्याचा स्वस्त मार्ग हवा आहे.",
                "ta": "விழாவிற்கு இங்கிருந்து {PLACE} க்கு செல்ல மலிவான வழி தேவை.",
                "te": "పండుగకు ఇక్కడి నుండి {PLACE} కి చౌక ప్రయాణ మార్గం కావాలి.",
            },
        },
        {
            "id": "transport_2", "slots": ["DATE"],
            "text": {
                "en": "I want to book a train ticket to go home for {DATE}.",
                "hi": "मैं {DATE} के लिए घर जाने की ट्रेन टिकट बुक करना चाहता हूं।",
                "bn": "আমি {DATE} এর জন্য বাড়ি যাওয়ার ট্রেনের টিকিট বুক করতে চাই।",
                "or": "ମୁଁ {DATE} ପାଇଁ ଘରକୁ ଯିବାର ଟ୍ରେନ ଟିକେଟ ବୁକ କରିବାକୁ ଚାହେଁ।",
                "mr": "मला {DATE} साठी घरी जाण्याचे ट्रेनचे तिकीट बुक करायचे आहे.",
                "ta": "நான் {DATE} க்கு வீட்டிற்கு செல்ல ரெயில் டிக்கெட் பதிவு செய்ய விரும்புகிறேன்.",
                "te": "నేను {DATE} కి ఇంటికి వెళ్లడానికి రైలు టికెట్ బుక్ చేయాలనుకుంటున్నాను.",
            },
        },
        {
            "id": "transport_3", "slots": ["AMOUNT"],
            "text": {
                "en": "The bus fare has increased to {AMOUNT} rupees which I cannot afford every week.",
                "hi": "बस का किराया {AMOUNT} रुपये तक बढ़ गया है जो मैं हर हफ्ते नहीं दे सकता।",
                "bn": "বাসের ভাড়া {AMOUNT} টাকা বেড়ে গেছে যা আমি প্রতি সপ্তাহে দিতে পারি না।",
                "or": "ବସ ଭଡ଼ା {AMOUNT} ଟଙ୍କାକୁ ବୃଦ୍ଧି ପାଇଛି ଯାହା ମୁଁ ପ୍ରତି ସପ୍ତାହ ଦେଇ ପାରିବି ନାହିଁ।",
                "mr": "बसचे भाडे {AMOUNT} रुपयांपर्यंत वाढले आहे जे मला दर आठवड्याला परवडत नाही.",
                "ta": "பேருந்து கட்டணம் {AMOUNT} ரூபாயாக உயர்ந்துவிட்டது, இதை வாரந்தோறும் என்னால் தர முடியாது.",
                "te": "బస్సు చార్జీ {AMOUNT} రూపాయలకు పెరిగింది, ఇది నేను ప్రతి వారం భరించలేను.",
            },
        },
        {
            "id": "transport_4", "slots": ["PLACE", "DURATION"],
            "text": {
                "en": "My luggage was lost on the bus from {PLACE} and I have been waiting for {DURATION}.",
                "hi": "मेरा सामान {PLACE} से आने वाली बस में खो गया और मैं {DURATION} से इंतजार कर रहा हूं।",
                "bn": "{PLACE} থেকে আসা বাসে আমার মালপত্র হারিয়ে গেছে এবং আমি {DURATION} ধরে অপেক্ষা করছি।",
                "or": "{PLACE} ରୁ ଆସୁଥିବା ବସରେ ମୋର ସାମାନ ହଜିଗଲା ଏବଂ ମୁଁ {DURATION} ଧରି ଅପେକ୍ଷା କରୁଛି।",
                "mr": "{PLACE} वरून येणाऱ्या बसमध्ये माझे सामान हरवले आणि मी {DURATION} पासून वाट पाहत आहे.",
                "ta": "{PLACE} இலிருந்து வந்த பேருந்தில் என் பொருட்கள் தொலைந்துவிட்டன, {DURATION} காத்திருக்கிறேன்.",
                "te": "{PLACE} నుండి వచ్చిన బస్సులో నా సామాను పోయింది, నేను {DURATION} నుండి వేచి ఉన్నాను.",
            },
        },
    ],
    "workplace_safety": [
        {
            "id": "workplace_safety_1", "slots": ["EMPLOYER"],
            "text": {
                "en": "{EMPLOYER} does not provide safety helmets or gloves at the construction site.",
                "hi": "{EMPLOYER} निर्माण स्थल पर सुरक्षा हेलमेट या दस्ताने नहीं देता है।",
                "bn": "{EMPLOYER} নির্মাণ স্থলে সুরক্ষা হেলমেট বা গ্লাভস দেয় না।",
                "or": "{EMPLOYER} ନିର୍ମାଣ ସ୍ଥଳରେ ସୁରକ୍ଷା ହେଲମେଟ୍ କିମ୍ବା ଗ୍ଲୋଭସ୍ ଦିଅନ୍ତି ନାହିଁ।",
                "mr": "{EMPLOYER} बांधकाम स्थळावर सुरक्षा हेल्मेट किंवा हातमोजे देत नाही.",
                "ta": "{EMPLOYER} கட்டுமான தளத்தில் பாதுகாப்பு தலைக்கவசம் அல்லது கையுறைகள் தரவில்லை.",
                "te": "{EMPLOYER} నిర్మాణ స్థలంలో భద్రతా హెల్మెట్‌లు లేదా గ్లోవ్‌లు ఇవ్వడం లేదు.",
            },
        },
        {
            "id": "workplace_safety_2", "slots": ["TRADE", "PLACE"],
            "text": {
                "en": "I was injured as a {TRADE} while working at the site in {PLACE}.",
                "hi": "मैं {PLACE} में साइट पर काम करते हुए {TRADE} के रूप में घायल हो गया।",
                "bn": "আমি {PLACE} এর সাইটে {TRADE} হিসেবে কাজ করার সময় আঘাত পেয়েছি।",
                "or": "ମୁଁ {PLACE} ର ସାଇଟରେ {TRADE} ଭାବରେ କାମ କରୁଥିବାବେଳେ ଆଘାତ ପାଇଲି।",
                "mr": "मी {PLACE} येथील साइटवर {TRADE} म्हणून काम करताना जखमी झालो.",
                "ta": "நான் {PLACE} இல் உள்ள தளத்தில் {TRADE} ஆக வேலை செய்யும்போது காயமடைந்தேன்.",
                "te": "నేను {PLACE} లోని సైట్‌లో {TRADE} గా పని చేస్తున్నప్పుడు గాయపడ్డాను.",
            },
        },
        {
            "id": "workplace_safety_3", "slots": ["DURATION"],
            "text": {
                "en": "I have been working for {DURATION} without a single day off.",
                "hi": "मैं {DURATION} से एक भी दिन की छुट्टी के बिना काम कर रहा हूं।",
                "bn": "আমি {DURATION} ধরে একদিনও ছুটি না নিয়ে কাজ করছি।",
                "or": "ମୁଁ {DURATION} ଧରି ଗୋଟିଏ ଦିନ ଛୁଟି ବିନା କାମ କରୁଛି।",
                "mr": "मी {DURATION} पासून एकही दिवस सुट्टी न घेता काम करत आहे.",
                "ta": "நான் {DURATION} ஒரு நாள் கூட ஓய்வு இல்லாமல் வேலை செய்கிறேன்.",
                "te": "నేను {DURATION} ఒక్క రోజు కూడా విరామం లేకుండా పని చేస్తున్నాను.",
            },
        },
        {
            "id": "workplace_safety_4", "slots": ["AMOUNT"],
            "text": {
                "en": "I want to claim {AMOUNT} rupees as compensation for my accident at work.",
                "hi": "मैं काम पर हुई मेरी दुर्घटना के लिए {AMOUNT} रुपये का मुआवजा चाहता हूं।",
                "bn": "আমি কাজে দুর্ঘটনার জন্য {AMOUNT} টাকা ক্ষতিপূরণ দাবি করতে চাই।",
                "or": "ମୁଁ କାମରେ ହୋଇଥିବା ମୋର ଦୁର୍ଘଟଣା ପାଇଁ {AMOUNT} ଟଙ୍କା କ୍ଷତିପୂରଣ ଦାବି କରିବାକୁ ଚାହେଁ।",
                "mr": "मला कामावर झालेल्या अपघातासाठी {AMOUNT} रुपये भरपाई मागायची आहे.",
                "ta": "வேலையில் ஏற்பட்ட எனது விபத்துக்கு {AMOUNT} ரூபாய் இழப்பீடு கோர விரும்புகிறேன்.",
                "te": "పనిలో జరిగిన నా ప్రమాదానికి {AMOUNT} రూపాయల నష్టపరిహారం క్లెయిమ్ చేయాలనుకుంటున్నాను.",
            },
        },
    ],
}

# Sanity check helper (imported by tests / generation script)
def validate_templates() -> None:
    from config import LANG_CODES, DOMAINS

    assert set(TEMPLATES.keys()) == set(DOMAINS), "domain mismatch in TEMPLATES"
    for domain, tmpls in TEMPLATES.items():
        for t in tmpls:
            assert set(t["text"].keys()) == set(LANG_CODES), f"{t['id']} missing a language"
            for lang, sent in t["text"].items():
                for slot in t["slots"]:
                    assert f"{{{slot}}}" in sent, f"{t['id']}/{lang} missing slot {{{slot}}}"


if __name__ == "__main__":
    validate_templates()
    n = sum(len(v) for v in TEMPLATES.values())
    print(f"OK: {len(TEMPLATES)} domains, {n} templates, "
          f"{n * 7} authored sentences.")
