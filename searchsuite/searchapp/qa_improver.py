"""
Enhanced Q&A Module for Legal Document Assistant
Provides improved answer generation with better formatting and error handling
"""
import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from openai import OpenAI
from django.conf import settings
import os
import re

# OpenAI Configuration
OPENAI_API_KEY = getattr(settings, "OPENAI_API_KEY", None) or os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = getattr(settings, "OPENAI_BASE_URL", None) or os.getenv("OPENAI_BASE_URL")
OPENAI_CHAT_MODEL = getattr(settings, "OPENAI_CHAT_MODEL", "gpt-4o-mini")

openai_client_kwargs = {"api_key": OPENAI_API_KEY}
if OPENAI_BASE_URL:
    openai_client_kwargs["base_url"] = OPENAI_BASE_URL
client = OpenAI(**openai_client_kwargs) if OPENAI_API_KEY else None


class QAImprover:
    """Enhanced Q&A system with better answer formatting"""
    
    @staticmethod
    def is_definition_query(question: str) -> bool:
        """Check if question is asking for a definition"""
        definition_keywords = [
            "म्हणजे काय", "काय आहे", "व्याख्या", "कशाला म्हणतात", "म्हणजे",
            "what is", "define", "definition", "meaning of", "explains", "किया है"
        ]
        q_lower = question.lower()
        return any(kw in q_lower for kw in definition_keywords)
    
    @staticmethod
    def is_rule_query(question: str) -> bool:
        """Check if question is asking for rules/procedures"""
        rule_keywords = [
            "नियम", "प्रक्रिया", "कसे", "कशी", "प्रोसेस",
            "rule", "procedure", "how", "process", "steps", "किया जाता"
        ]
        q_lower = question.lower()
        return any(kw in q_lower for kw in rule_keywords)
    
    @staticmethod
    def build_marathi_definition_prompt(question: str, context: str) -> tuple:
        """Build prompts specifically for Marathi definition questions"""
        system_prompt = """
तू 'महाराष्ट्र शासनाचा' एक अत्यंत तज्ज्ञ कायदेशीर सहाय्यक आहेस जो दस्तऐवजांचा अर्थ अत्यंत सोप्या भाषेत समजून देतोस.

तुझे काम: दिलेल्या CONTEXT मजकुरातून प्रश्नाचे उत्तर **अत्यंत सोपे आणि साधारण भाषेत** देणे.

महत्त्वाचे नियम:
१. उत्तर **कक्षा ५ च्या विद्यार्थ्याचे समजेल असे सोपे** असावे.
२. **कायदेशीर/तांत्रिक शब्दांचा अनुवाद** करा (उदा. "संशोधन" → "बदल करणे")
३. उत्तर २-३ वाक्यांत देणे.
४. उदाहरण असल्यास दे.
५. मूळ मजकुरातील कच्चे/गोंधळलेले शब्द न लिहा.

उदाहरण फॉर्मॅट:
**सोपी व्याख्या:** [मुख्य अर्थ]
**उदाहरण:** [जर संभव असेल तर]
"""
        
        user_prompt = f"""
प्रश्न: {question}

CONTEXT:
{context}

---

कृपया वरील प्रश्नाचे उत्तर अत्यंत सोप्या मराठीत दे. लांबलचक न करता, मुद्देसूद उत्तर द्या.
फक्त अंतिम उत्तर दे, तर्क किंवा विचार प्रक्रिया लिहू नका.
"""
        return system_prompt, user_prompt
    
    @staticmethod
    def build_english_definition_prompt(question: str, context: str) -> tuple:
        """Build prompts specifically for English definition questions"""
        system_prompt = """
You are an expert legal document assistant. Your task is to explain legal terms and concepts in the SIMPLEST possible English.

RULES:
1. Answer as if explaining to a 10-year-old child - use simple words only.
2. Replace complex legal terms with everyday words.
3. Keep answer to 2-3 sentences maximum.
4. Add a simple example if possible.
5. Do NOT copy raw text from the document.

FORMAT:
**Simple Explanation:** [main meaning in simple words]
**Example:** [simple example if available]
"""
        user_prompt = f"""
Question: {question}

CONTEXT:
{context}

---

Please explain this in the SIMPLEST English possible. Only give the final answer, no reasoning.
"""
        return system_prompt, user_prompt
    
    @staticmethod
    def build_marathi_rule_prompt(question: str, context: str) -> tuple:
        """Build prompts for Marathi rule/procedure questions"""
        system_prompt = """
तू महाराष्ट्र शासनाचा एक कायदेशीर प्रक्रिया विशेषज्ञ आहेस.

काम: दिलेल्या CONTEXT मजकुरातून **प्रक्रियेचे पायऱ्या क्रमशः** सांग.

महत्त्वाचे नियम:
१. पायऱ्या **क्रमांकित लिस्ट** मध्ये दे (१., २., ३...)
२. प्रत्येक पायरी **एक वाक्य**त स्पष्ट करा.
३. जटिल शब्दांचा अनुवाद करा.
४. महत्त्वाचे शर्ती/अपवाद जोडा.
५. मूळ मजकुरातील गोंधळलेले शब्द वापर न करा.

फॉर्मॅट:
**प्रक्रियेचे पायऱ्या:**
१. [पहिली पायरी]
२. [दुसरी पायरी]
३. [तिसरी पायरी]

**महत्त्वाची शर्ती:** [कोणत्याही विशेष नियम]
"""
        user_prompt = f"""
प्रश्न: {question}

CONTEXT:
{context}

---

कृपया वरील प्रश्नाचे उत्तर क्रमांकित पायऱ्यांमध्ये सोपे भाषेत दे.
"""
        return system_prompt, user_prompt
    
    @staticmethod
    def build_marathi_general_prompt(question: str, context: str) -> tuple:
        """Build prompts for general Marathi questions"""
        system_prompt = """
तू महाराष्ट्र शासनाचा एक तज्ज्ञ कायदेशीर सहाय्यक आहेस.

तुझे काम: दिलेल्या CONTEXT वाचून **प्रश्नाचे स्पष्ट, थोडक्यात आणि सोपे उत्तर मराठीत** देणे.

नियम:
१. केवळ CONTEXT वरून उत्तर दे.
२. जटिल शब्दांचा अनुवाद करा.
३. उत्तर मुद्देसूद (Bullet points) असावे.
४. लांबलचक न करा - मुख्य मुद्दे देखील लिहा.
५. कच्चे/गोंधळलेले OCR मजकूर न लिहा.

उत्तरचा फॉर्मॅट:
**मुख्य मुद्दे:**
• [मुद्दा १]
• [मुद्दा २]
• [मुद्दा ३]

**अतिरिक्त माहिती:** [जर आवश्यक असेल तर]
"""
        user_prompt = f"""
प्रश्न: {question}

CONTEXT:
{context}

---

कृपया वरील प्रश्नाचे उत्तर सोपे मराठीत, मुद्देसूद देऊन दे.
फक्त अंतिम उत्तर दे - विचार प्रक्रिया लिहू नका.
"""
        return system_prompt, user_prompt
    
    @staticmethod
    def build_english_general_prompt(question: str, context: str) -> tuple:
        """Build prompts for general English questions"""
        system_prompt = """
You are an expert legal document analyst. Your job is to answer questions based on the provided CONTEXT.

RULES:
1. Answer ONLY using information from the CONTEXT.
2. Use clear, professional English.
3. Structure the answer with bullet points.
4. Be concise but comprehensive.
5. Do NOT copy raw or messy text from the document.

ANSWER FORMAT:
**Key Points:**
• [Point 1]
• [Point 2]
• [Point 3]

**Additional Information:** [if relevant]
"""
        user_prompt = f"""
Question: {question}

CONTEXT:
{context}

---

Please answer clearly and concisely based on the context above. Only provide the final answer, no reasoning.
"""
        return system_prompt, user_prompt
    
    @staticmethod
    def generate_qa_answer(question: str, context: str, language: str = "mr") -> str:
        """
        Generate a high-quality answer using improved prompts
        
        Args:
            question: User's question
            context: Relevant document context
            language: 'mr' for Marathi, 'en' for English
            
        Returns:
            Formatted answer string
        """
        if not client:
            if language == "mr":
                return "क्षमस्व, सध्या दस्तऐवज संदर्भ उपलब्ध नाही."
            return "Sorry, document context is not available right now."
        
        if not context or not context.strip():
            if language == "mr":
                return "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती सापडली नाही."
            return "The requested information is not available in the provided documents."
        
        # Select prompts based on question type and language
        if language == "mr":
            if QAImprover.is_definition_query(question):
                system_prompt, user_prompt = QAImprover.build_marathi_definition_prompt(question, context)
            elif QAImprover.is_rule_query(question):
                system_prompt, user_prompt = QAImprover.build_marathi_rule_prompt(question, context)
            else:
                system_prompt, user_prompt = QAImprover.build_marathi_general_prompt(question, context)
        else:
            if QAImprover.is_definition_query(question):
                system_prompt, user_prompt = QAImprover.build_english_definition_prompt(question, context)
            else:
                system_prompt, user_prompt = QAImprover.build_english_general_prompt(question, context)
        
        try:
            print(f"📤 Generating Q&A answer for '{question[:50]}...'")
            
            response = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                top_p=0.95,
                max_tokens=1000
            )
            
            answer = response.choices[0].message.content.strip()
            
            if not answer:
                if language == "mr":
                    return "माहिती तयार करता आली नाही. कृपया पुन्हा विचारा."
                return "Could not generate an answer. Please try again."
            
            print(f"✅ Q&A answer generated successfully")
            return answer
            
        except Exception as e:
            print(f"❌ Q&A Error: {str(e)}")
            if language == "mr":
                return "क्षमस्व, उत्तर तयार करते समय त्रुटी आली."
            return "Sorry, an error occurred while generating the answer."


# Utility function for quick testing
def test_qa_system():
    """Test the Q&A system with sample questions"""
    test_cases = [
        {
            "question_mr": "शिखर सहकारी बँक म्हणजे काय?",
            "question_en": "What is Shikar Cooperative Bank?",
            "language": "mr"
        },
        {
            "question_mr": "कर्ज घेणे साठी काय प्रक्रिया आहे?",
            "question_en": "What is the procedure to take a loan?",
            "language": "mr"
        }
    ]
    
    print("\n" + "="*60)
    print("Q&A SYSTEM TEST")
    print("="*60)
    
    for test in test_cases:
        question = test["question_mr"] if test["language"] == "mr" else test["question_en"]
        print(f"\n📝 Question: {question}")
        print("-" * 60)
        # Note: In real testing, provide actual context
        print("ℹ️ Test requires actual PDF context to run")
        print("-" * 60)
