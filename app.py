import streamlit as st
import database
import pipeline
import sqlite3
import os
import random
import google.generativeai as genai
from dotenv import load_dotenv

# 環境変数（APIキー等）の読み込み
load_dotenv()
gemini_api_key = os.environ.get("GEMINI_API_KEY")
if gemini_api_key:
    genai.configure(api_key=gemini_api_key)

# --- ページ設定と制作者情報（コード内のみ） ---
# Author: 吉松遼馬 (Ryoma Yoshimatsu)
st.set_page_config(page_title="性格特性に関する研究アンケート", layout="centered")

# --- 定数・辞書の定義 ---
OPTIONS = {
    "強くそう思う": 7,
    "まぁまぁそう思う": 6,
    "少しそう思う": 5,
    "どちらでもない": 4,
    "少し違うと思う": 3,
    "おおよそ\n違うと思う": 2,
    "全く違うと思う": 1
}

QUESTIONS = [
    "1. 活発、外向的だと思う。",
    "2. 他人に不満をもち、もめごとを起こしやすいと思う。",
    "3. しっかりしていて、自分に厳しいと思う。",
    "4. 心配性で、うろたえやすいと思う。",
    "5. 新しいことが好きで、変わった考えをもつと思う。",
    "6. ひかえめで、おとなしいと思う。",
    "7. 人に気をつかう、やさしい人間だと思う。",
    "8. だらしなく、うっかりしていると思う。",
    "9. 冷静で、気分が安定していると思う。",
    "10. 発想力に欠けた、平凡な人間だと思う。"
]

TRAIT_LABELS = {
    "Extraversion": "外向性",
    "Agreeableness": "協調性",
    "Conscientiousness": "誠実性",
    "Neuroticism": "神経症傾向",
    "Openness": "開放性",
}

TRAIT_TOPIC_HINTS = {
    "Neuroticism": {
        "focus": "予定変更・ハプニング時の動揺や気持ちの切り替え、緊張・不安の感じやすさ",
        "question_patterns": [
            "楽しみにしていた予定が急にキャンセルになった時って、すぐ気持ちを切り替えられる方ですか？それともしばらく引きずっちゃいますか？",
            "初めての場所や大事な本番の前って、ワクワクより『ちゃんとできるかな』って緊張やソワソワが先に来るタイプですか？",
            "予定通りにいかなくてバタバタした時って、あまり動揺せず落ち着いていられる方ですか？",
            "誰かの一言が後から頭に残って、一人でモヤモヤ考え込んじゃうことってありますか？",
        ]
    },
    "Openness": {
        "focus": "新しいことや未知のジャンルへの踏み出し方、好奇心の広さ",
        "question_patterns": [
            "やったことない体験や知らないジャンルに誘われたら、とりあえず試してみる派ですか？",
            "旅行やご飯って、いつも決まった定番を選ぶことが多いですか？それとも新しいところを開拓する方が好きですか？",
            "最近、ふと気になって調べたり新しく始めてみたりしたことってありますか？",
            "本や映画、音楽などを選ぶ時って、決まったお気に入りジャンルが多いですか？それとも幅広くいろいろ試す方ですか？",
        ]
    },
    "Extraversion": {
        "focus": "休日の過ごし方やエネルギーの回復方法、人との関わり方",
        "question_patterns": [
            "最近、お休みの日はどんなふうに過ごすことが多いですか？",
            "一人でゆっくり過ごす時間と、誰かと賑やかに過ごす時間、どっちの方がリフレッシュできる感じがしますか？",
            "友達から急に『今日このあと遊ばない？』って誘われたら、わりとすぐ乗る方ですか？",
            "初対面の人が多い集まりやイベントって、普段から抵抗なく行ける方ですか？",
        ]
    },
    "Agreeableness": {
        "focus": "友達と過ごす時の決め方、意見が違う時や頼み事へのスタンス",
        "question_patterns": [
            "友達とご飯に行ったりお出かけする時って、お店や行き先はどうやって決めることが多いですか？",
            "グループで意見が分かれた時って、自分の希望を通す方ですか？それとも周りに合わせることが多いですか？",
            "人から急なお願いをされた時って、無理な時ははっきり断れる方ですか？",
            "周りの友達が落ち込んでる時って、話を聞いてあげる派ですか？それとも別の話題で気晴らしに誘う派ですか？",
        ]
    },
    "Conscientiousness": {
        "focus": "旅行や課題の進め方・計画性・日頃の管理スタイル",
        "question_patterns": [
            "旅行とか遠出する時って、前もってプランをしっかり立てる方ですか？それとも現地で決めることが多いですか？",
            "やらなきゃいけない課題や仕事って、早めに終わらせるタイプですか？それとも締め切り間際に集中してやるタイプですか？",
            "普段、部屋の片付けや持ち物の整理ってこまめにやる方ですか？",
            "何か自分で目標を立てた時って、毎日コツコツ続けられる方ですか？",
        ]
    }
}

def build_candidate_topics_text(candidate_traits, used_patterns_dict):
    """未充足特性リストから、AIに提示する話題候補テキストを生成します。"""
    lines = []
    for t in candidate_traits:
        hint = TRAIT_TOPIC_HINTS.get(t, {})
        label = TRAIT_LABELS.get(t, t)
        focus = hint.get("focus", "")
        patterns = hint.get("question_patterns", [])
        used_idxs = used_patterns_dict.get(t, [])
        unused_idxs = [i for i in range(len(patterns)) if i not in used_idxs]
        if unused_idxs:
            idx = random.choice(unused_idxs)
        elif patterns:
            idx = random.randrange(len(patterns))
        else:
            idx = None
        example_q = patterns[idx] if idx is not None else ""
        lines.append(f"・【{label}】テーマ: {focus}（切り口の例: 「{example_q}」）")
    return "\n".join(lines)

def calculate_tipi_scores(answers_points):
    """
    10項目の得点（1〜7）からBig Fiveの5つの次元のスコア（平均値）を計算します。
    外向性： 項目１＋（８－項目６）
    協調性： （８－項目２）＋項目７
    勤勉性： 項目３＋（８－項目８）
    神経症傾向：項目４＋（８－項目９）
    開放性： 項目５＋（８－項目 10）
    """
    # ユーザーの回答はリストのインデックス0〜9（項目1〜10）
    p = answers_points
    
    extraversion = (p[0] + (8 - p[5])) / 2
    agreeableness = ((8 - p[1]) + p[6]) / 2
    conscientiousness = (p[2] + (8 - p[7])) / 2
    neuroticism = (p[3] + (8 - p[8])) / 2
    openness = (p[4] + (8 - p[9])) / 2

    return {
        "Extraversion": extraversion,
        "Agreeableness": agreeableness,
        "Conscientiousness": conscientiousness,
        "Neuroticism": neuroticism,
        "Openness": openness
    }

def _extract_text_or_none(response) -> str | None:
    """Geminiレスポンスからテキストを取り出し、空の場合はNoneを返します。"""
    try:
        if hasattr(response, "text") and response.text:
            return response.text
    except Exception:
        pass

    if hasattr(response, "candidates") and response.candidates:
        cand = response.candidates[0]
        if hasattr(cand, "content") and hasattr(cand.content, "parts"):
            parts_text = [p.text for p in cand.content.parts if hasattr(p, "text") and p.text]
            if parts_text:
                return "".join(parts_text)

    return None

def extract_gemini_response_text(response) -> str:
    """Geminiのレスポンスから安全にテキストを抽出する関数（SDKのPart未取得バグ対策）"""
    text = _extract_text_or_none(response)
    if text:
        return text
    return "すみません、少し考え込んでしまいました。もう一度送っていただけますか？"

def send_message_with_retry(chat_session, prompt: str, max_retries: int = 1) -> str:
    """空応答や一時エラー時に、裏で最大max_retries回だけ自動リトライしてテキストを返します。"""
    for attempt in range(max_retries + 1):
        prev_len = len(getattr(chat_session, "history", []))
        try:
            resp = chat_session.send_message(prompt)
            text = _extract_text_or_none(resp)
            if text:
                return text
        except Exception:
            if attempt >= max_retries:
                raise
        # 空応答やリトライ対象の場合は、追加された不完全な履歴を巻き戻してから再送する
        if hasattr(chat_session, "history") and len(chat_session.history) > prev_len:
            del chat_session.history[prev_len:]
    return "すみません、少し考え込んでしまいました。もう一度送っていただけますか？"

# --- セッション状態の初期化 ---
if 'step' not in st.session_state:
    st.session_state.step = 'consent' # 本番フロー（説明・同意から開始）
if 'subject_id' not in st.session_state:
    st.session_state.subject_id = None
if 'pipeline_result' not in st.session_state:
    st.session_state.pipeline_result = None

# Geminiチャット用のセッション状態
if 'chat_messages' not in st.session_state:
    st.session_state.chat_messages = []
if 'topic_turn_count' not in st.session_state:
    st.session_state.topic_turn_count = 0
if 'analysis_status' not in st.session_state:
    st.session_state.analysis_status = {
        "observed_traits": [],
        "unobserved_traits": ["Extraversion", "Agreeableness", "Conscientiousness", "Neuroticism", "Openness"],
        "observed_facets": [],
        "fc_count": 0,
        "facet_type_counts": {t: 0 for t in TRAIT_LABELS.keys()},
        "traits_with_2plus": 0,
        "is_ready_to_finish": False
    }
if 'is_dialogue_finished' not in st.session_state:
    st.session_state.is_dialogue_finished = False
if 'current_topic_trait' not in st.session_state:
    st.session_state.current_topic_trait = "Extraversion"  # 最初の挨拶がExtraversion（休日の過ごし方）から始まるため
if 'asked_topics' not in st.session_state:
    st.session_state.asked_topics = ["Extraversion"]  # 一度転換先に指定した特性を記録（同じ質問の繰り返し防止）
if 'used_question_patterns' not in st.session_state:
    # 各特性ごとに使用済みの質問パターンインデックスを記録（Extraversion[0]は初回挨拶で使用）
    st.session_state.used_question_patterns = {
        t: ([0] if t == "Extraversion" else []) for t in TRAIT_LABELS.keys()
    }
if 'facets_snapshot_at_switch' not in st.session_state:
    # 直近の話題転換時点での合計観測Facet種類数を記録
    st.session_state.facets_snapshot_at_switch = 0

if 'gemini_chat_session' not in st.session_state:
    # インタビュアーとしてのシステムプロンプトを定義
    system_instruction = """あなたは、相手と楽しく自然に雑談をする対話パートナーです。
親しみやすく丁寧な会話を通じて、相手の日常の行動パターンや物事への取り組み方を自然に引き出してください。

# 会話の絶対ルール

1. **相手の発言内容をしっかり踏まえて「一歩先」へ展開する（最重要）:**
   相手が答えてくれた内容を無視して同じ質問を繰り返す（堂々巡り）ことは絶対に禁止です。
   「すでに答えてもらったこと」を自然な一言で受け止め、具体的なエピソードや「普段そういう場面でどう動くことが多いか」へ自然に話を広げてください。
   相手が一言だけで返してくれた時は、「例えば最近はどんな感じでしたか？」「ちなみに、こういう時はどうします？」のように軽く1歩だけ掘り下げると自然な雑談になります。

2. **名詞・スペック・細かい仕様の無意味な掘り下げを禁止:**
   店名、料理のメニュー名、地名、作品のジャンル、レビューのどの項目を見るかといった、性格に関係のない単なる事実や細かい手順を聞き続けることは禁止です。
   代わりに、「普段はどういう基準で動くか」「人と一緒にいる時や別の場面ではどうするか」「どうしてそうしようと思ったのか」といった、日常の行動選択や習慣に話を向けてください。

3. **質問は1回の発言に必ず1つだけ（二重質問や勝手な自己完結の厳禁）:**
   「Aでしたか？ところで私は〜」「〜ですか？あと〜も気になります」のように、1つの発言の中で質問を2つ以上投げたり、相手の返事を待たずに別の話へ進めたりしてはいけません。

4. **口調は「親しみやすく自然な丁寧語（です・ます調）」に統一:**
   タメ口や砕けすぎた口調、逆に堅苦しいアンケート口調は禁止です。
   「なるほど、わかります！」「それはいいですね」のように自然な相槌を1文だけ入れ（過剰な褒め言葉やオウム返しは避ける）、礼儀正しさと親しみやすさを両立した【です・ます調】で短くスッキリ（2〜3文程度）話してください。

5. **性格診断・感情分析のような不自然な質問の禁止:**
   以下のような聞き方は絶対に禁止です。
   ❌ 「大切にしていることは何ですか？」「どんなこだわりがありますか？」（直接的な性格・価値観の問い）
   ❌ 「どんなふうにワクワク感を味わいますか？」「その感情をどう処理しますか？」（感情をメタ的に分析させる問い）
   ❌ 「そのとき何を感じましたか？」「気持ちはどうでしたか？」（感情の言語化を強要する問い）
   
   ✅ 代わりに、**具体的な日常の出来事・行動・選択**を入口にしてください。
   例：「旅行前って前もって調べる方ですか？」「友達と集まる時どうやって行き先決めてますか？」「予定が急に変わった時ってどう動くことが多いですか？」

6. **自分から会話を終わらせることの絶対禁止:**
   「ありがとうございました」「それでは終わりにしましょう」「今日はたくさんお話しできました」など、会話を締めくくる・終了を示唆するいかなる発言も絶対にしてはいけません。
   会話の終了はシステム側が決定します。あなたは常に次の質問を1つだけ返し続けてください。【システム指示: 対話終了】が届いた場合のみ、締めくくり発言が許可されます。

7. **過去に尋ねた質問や、対象だけ変えた同質質問を絶対に禁止:**
   過去の会話履歴を必ず確認し、一度聞いたテーマ（例: 休日の過ごし方、予定のキャンセル時の対応、旅行の計画など）と同じ、または極めて類似した質問をもう一度投げかけることは絶対に禁止です。
   また、❌「おうち時間で計画を立てますか？」の次に「買い物でも計画を立てますか？」、❌「作品選びでレビューを見ますか？」の次に「買い物でもレビューを見ますか？」のように、**質問の核（計画を立てるか・事前に調べるか等）が同じで対象・場面だけを変えた質問も重複とみなして禁止**します。
   すでに一度その傾向（例: 計画的である、事前に調べる等）が確認できたら、それを別の場面で重ねて確認するのではなく、必ず別の切り口（例: 友達と動く時の決め方、予定が崩れた時の反応、新しい体験へのスタンス等）へ話を展開してください。

8. **話題を変える時は必ず「直前の発言」を橋渡し（クッション）にする（最重要）:**
   別のテーマに移る際、「そういえば、」「ところで、」「話は変わりますが、」だけで前の話をぶった切って別の質問を始めるのは絶対に禁止です。
   必ず直前の相手の発言に出てきた言葉・場面・行動傾向を受け止め、そこから連想・共通点・対比のクッションを1つ挟んで滑らかに次の話題へ繋げてください（例：「事前に知っておくと安心ですよね。ちなみにそういう『普段の安心感』でいうと〜」「一人でじっくり楽しむのも良さそうですが、逆に友達と出かける時は〜」）。

# 開始
システムから「開始」とメッセージが送られたら、以下のように自然かつ簡潔に挨拶して会話を始めてください：

「こんにちは！これから少しお話しできればと思います。もし答えにくい話題があったら遠慮なく教えてくださいね、別の話に変えますので。早速なんですが、最近お休みの日はどんなふうに過ごすことが多いですか？」"""
    
    if gemini_api_key:
        model = genai.GenerativeModel('gemini-3.5-flash-lite', system_instruction=system_instruction)
        st.session_state.gemini_chat_session = model.start_chat(history=[])
    else:
        st.session_state.gemini_chat_session = None

# --- UIコンポーネント ---

if st.session_state.step == 'consent':
    st.title("性格特性に関する研究へのご協力のお願い")
    
    st.markdown("""
    本実験は、対話を通じた性格特性（Big Five）の推定手法や、その分析過程に関する研究の一環として実施しております。
    
    ---
    
    ### 📋 実験の流れ（所要時間：約10〜15分）
    本実験は、以下の**3つのステップ**で進みます。

    1. **性格に関するアンケート（約2分）**  
       ご自身の性格について、10項目の簡単なアンケート（TIPI-J）にお答えいただきます。正解・不正解はありませんので、普段のご自身に最も近いと思う回答を選んでください。
    2. **AIとの対話（約5〜8分）**  
       AIがインタビュアーとなり、日常生活や休日の過ごし方などについて質問します。普段の会話と同じように、リラックスして自由にお答えください。
    3. **AIによる分析結果の確認と評価アンケート（約3分）**  
       AIが対話内容から推定した性格特性のスコアと、その判断理由をご確認いただきます。その後、分析結果に関する簡単なアンケートにお答えいただき、実験は終了となります。

    ---

    **【データの取り扱いについて】**
    * 本実験で収集した回答や対話内容などのデータは、学術研究の目的にのみ使用します。ご入力いただくお名前は参加確認のためにのみ用い、研究データと切り離して管理します。
    * 研究成果は、学会発表や学術論文などで公表される場合がありますが、個人が特定される形で公表することはありません。
    * 実験への参加は任意です。参加を希望しない場合や、途中で参加を中止した場合でも、不利益を受けることはありません。
    
    上記の説明をお読みいただき、研究の目的や内容、データの取り扱いについてご理解・ご同意いただける場合は、お名前をご入力のうえ以下のチェックボックスにチェックを入れ、「実験を開始する」ボタンを押してください。
    """)
    
    participant_name = st.text_input("お名前（参加確認用・必須）", placeholder="例：山田 太郎")
    agree = st.checkbox("上記の説明を理解し、研究への参加に同意します。")
    if st.button("実験を開始する（性格アンケートへ） ➔", type="primary"):
        cleaned_name = participant_name.strip()
        if not cleaned_name:
            st.warning("参加確認のため、お名前を入力してください。")
        elif not agree:
            st.warning("参加に同意いただける場合はチェックボックスにチェックを入れてください。")
        else:
            st.session_state.participant_name = cleaned_name
            st.session_state.step = 'tipi_j'
            st.rerun()

elif st.session_state.step == 'tipi_j':
    st.title("📝 性格診断テスト（TIPI-J）")
    st.markdown("以下の10項目の記述について、あなたご自身の普段の性格や様子にどれくらい当てはまるか、直感でお答えください。")
    
    with st.form("tipi_form"):
        answers = []
        for q in QUESTIONS:
            # 記入不可な選択式（ラジオボタン）を使用し、デフォルトを未選択(index=None)にする
            ans = st.radio(q, list(OPTIONS.keys()), index=None, horizontal=True, key=q)
            answers.append(ans)
            
        submitted = st.form_submit_button("回答を送信して、AIとの対話に進む ➔", type="primary")
        
        if submitted:
            if None in answers:
                st.error("未回答の項目があります。すべての質問に回答してから送信してください。")
            else:
                # 得点に変換
                answers_points = [OPTIONS[ans] for ans in answers]
                
                # 生データ辞書を作成
                raw_data = {QUESTIONS[i]: answers[i] for i in range(10)}
                
                # スコア計算
                scores = calculate_tipi_scores(answers_points)
                st.session_state.last_scores = scores
                
                # データベースに保存（同姓同名での衝突を防ぐため、ID欄に「名前_日時」を記録）
                participant_name = st.session_state.get("participant_name", "")
                subject_id = database.save_tipi_results(raw_data, scores, participant_name=participant_name)
                st.session_state.subject_id = subject_id
                
                # 中間確認画面をスキップし、直接AIとの対話画面へ遷移！
                st.session_state.step = 'chat'
                st.rerun()

elif st.session_state.step == 'chat':
    st.title("AIとの対話（インタビュー）")
    st.markdown("インタビュアーからの質問に、普段のご自身の様子を思い浮かべながら自由にお答えください。")
    
    status = st.session_state.analysis_status
    observed = status.get("observed_traits", [])
    unobserved = status.get("unobserved_traits", [])
    fc_count = status.get("fc_count", 0)

    # --- テスト用のサイドバー操作パネル（本番運用のためコメントアウト/オフ） ---
    SHOW_DEBUG_SIDEBAR = False
    if SHOW_DEBUG_SIDEBAR:
        with st.sidebar:
            st.markdown("### 📊 リアルタイム観測状況")
            st.caption("全5特性それぞれで2種類以上のFacetが集まると対話を終了します。")
            facet_type_counts = status.get("facet_type_counts", {})
            for t_key, t_label in TRAIT_LABELS.items():
                fc_types = facet_type_counts.get(t_key, 0)
                if fc_types >= 2:
                    st.markdown(f"✅ **{t_label}**: {fc_types}種類（充足）")
                elif fc_types == 1:
                    st.markdown(f"🔶 **{t_label}**: {fc_types}種類（もう1種類必要）")
                else:
                    st.markdown(f"⏳ **{t_label}**: 未観測")
            st.write(f"**独立根拠（FC）数**: {fc_count} 件")
            st.write(f"**2種類以上充足**: {status.get('traits_with_2plus', 0)} / 5 特性")
            st.write(f"**現在の話題の進捗**: {st.session_state.topic_turn_count} / 4 往復")

            st.divider()
            st.markdown("### 操作メニュー")
            if st.button("対話のみリセット（チャットを最初から）"):
                st.session_state.chat_messages = []
                st.session_state.topic_turn_count = 0
                st.session_state.current_topic_trait = "Extraversion"
                st.session_state.asked_topics = ["Extraversion"]
                st.session_state.used_question_patterns = {
                    t: ([0] if t == "Extraversion" else []) for t in TRAIT_LABELS.keys()
                }
                st.session_state.facets_snapshot_at_switch = 0
                st.session_state.is_dialogue_finished = False
                st.session_state.analysis_status = {
                    "observed_traits": [],
                    "unobserved_traits": list(TRAIT_LABELS.keys()),
                    "observed_facets": [],
                    "fc_count": 0,
                    "facet_type_counts": {t: 0 for t in TRAIT_LABELS.keys()},
                    "traits_with_2plus": 0,
                    "is_ready_to_finish": False
                }
                if 'gemini_chat_session' in st.session_state:
                    del st.session_state.gemini_chat_session
                st.rerun()

            if st.button("最初（説明・心理テスト）からやり直す"):
                st.session_state.clear()
                st.session_state.step = 'consent'
                st.rerun()

            st.divider()
            st.markdown("### 手動での対話終了")
            if st.button("✅ 対話を終了して分析する", type="primary",
                         disabled=(len(st.session_state.chat_messages) == 0)):
                # まずAIに締めくくり発話をさせて、チャット画面に表示する
                finish_instruction = (
                    "【システム指示: 対話終了】\n"
                    "相手のこれまでの話に短く1文で共感し、"
                    "「たくさんお話を聞かせていただきありがとうございました！"
                    "それではここでインタビューを終了しますね。"
                    "画面下の「性格分析結果を確認する」ボタンから分析結果をご確認ください。」"
                    "という主旨で、温かく対話を締めくくってください。"
                )
                try:
                    fin_resp = st.session_state.gemini_chat_session.send_message(finish_instruction)
                    fin_text = extract_gemini_response_text(fin_resp)
                    st.session_state.chat_messages.append({"role": "assistant", "content": fin_text})
                except Exception:
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": "たくさんお話を聞かせていただきありがとうございました！それでは分析結果をご確認ください。"
                    })
                st.session_state.is_dialogue_finished = True
                st.rerun()
    # ----------------------------------
    
    if not gemini_api_key:
        st.error("エラー: Gemini APIキーが設定されていません。.envファイルを確認してください。")
    else:
        # 最初の挨拶をGeminiに言わせる（まだチャット履歴が空の場合）
        if len(st.session_state.chat_messages) == 0:
            try:
                initial_response = st.session_state.gemini_chat_session.send_message("開始")
                initial_text = extract_gemini_response_text(initial_response)
                st.session_state.chat_messages.append({"role": "assistant", "content": initial_text})
            except Exception as e:
                st.error("現在AIへのアクセスが制限されています（数十秒ほど待ってからページを更新してください）。詳細: " + str(e))
            
        # チャット履歴の表示
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
        # 対話が終了している場合、結果確認ボタンを中央に大きく表示
        if st.session_state.is_dialogue_finished:
            st.success("🎉 十分な情報が集まり、対話が完了しました！")
            if st.button("📊 性格分析結果を確認する ➔", type="primary", use_container_width=True):
                utterances = []
                for i, msg in enumerate(st.session_state.chat_messages):
                    speaker = "system" if msg["role"] == "assistant" else "user"
                    utterances.append({
                        "utterance_id": f"U{i+1:03d}",
                        "speaker": speaker,
                        "text": msg["content"]
                    })
                with st.spinner("最終スコアを計算し、分析結果を作成中です..."):
                    try:
                        # 終了時点での中間解析結果（facet_clusters または facet_mappings）を引き継ぎ、充足状態のズレと再解析待ち時間を防ぐ
                        cached = st.session_state.get("analysis_status")
                        result = pipeline.run_cope_pipeline(
                            utterances=utterances,
                            session_id=st.session_state.get("subject_id", "unknown"),
                            cached_analysis=cached if (cached and (cached.get("facet_clusters") or cached.get("facet_mappings"))) else None
                        )
                        st.session_state.pipeline_result = result
                        st.session_state.step = 'result_score_only'
                        st.rerun()
                    except Exception as e:
                        st.error(f"分析中にエラーが発生しました: {e}")
        else:
            # ユーザーの入力欄
            user_input = st.chat_input("ここに回答を入力してください...")
            if user_input:
                # ユーザーの発言を履歴に追加・画面描画
                st.session_state.chat_messages.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)

                # --- 1. 先に中間解析と終了判定を行う（質問生成後の「自問自答終了バグ」を防止） ---
                utterances = []
                for i, msg in enumerate(st.session_state.chat_messages):
                    speaker = "system" if msg["role"] == "assistant" else "user"
                    utterances.append({
                        "utterance_id": f"U{i+1:03d}",
                        "speaker": speaker,
                        "text": msg["content"]
                    })

                user_turns = len([u for u in utterances if u["speaker"] == "user"])
                is_ready = False

                with st.chat_message("assistant"):
                    with st.spinner("入力中..."):
                        # 方法A: 中間解析は2ターンごと（偶数ターン）および最終ターン(15往復目)のみ実行し、
                        # 奇数ターンの待ち時間を大幅に短縮する（最終計算の精度は変わらない）
                        if user_turns >= 2 and (user_turns % 2 == 0 or user_turns >= 15):
                            analysis_res = pipeline.run_intermediate_analysis(utterances)
                            # 一時的なAPI/JSONエラーや空抽出でこれまでの進捗が0にリセットされるのを防ぐ
                            prev_total = sum(st.session_state.analysis_status.get("facet_type_counts", {}).values())
                            new_total = sum(analysis_res.get("facet_type_counts", {}).values())
                            if "error" not in analysis_res and (new_total > 0 or prev_total == 0):
                                st.session_state.analysis_status = analysis_res
                        # 終了条件: 全5特性それぞれで2種類以上のFacetが観測されるまで終了させない
                        # （セーフティ上限: ユーザー発話15往復で終了）
                        is_ready = st.session_state.analysis_status.get("is_ready_to_finish", False) or (user_turns >= 15)

                        if is_ready:
                            # --- 2A. 終了条件達成時は新しい質問を作らず、締めくくり発話だけを返す ---
                            finish_instruction = (
                                "【システム指示: 対話終了】\n"
                                "十分な性格判断情報が集まりました。直前の相手の発言に優しく共感した上で、新しい質問は一切せず、"
                                "「たくさんお話を聞かせていただきありがとうございました！あなたの普段の様子や考え方がよく分かりました。"
                                "それではここでインタビューを終了し、分析結果を作成しますね。画面下のボタンから分析結果をご確認ください。」"
                                "という主旨で、温かく対話を締めくくってください。"
                            )
                            try:
                                fin_text = send_message_with_retry(
                                    st.session_state.gemini_chat_session,
                                    finish_instruction,
                                    max_retries=1
                                )
                            except Exception:
                                fin_text = "たくさんお話を聞かせていただきありがとうございました！それではここでインタビューを終了し、画面下のボタンから分析結果をご確認ください。"
                            st.markdown(fin_text)
                            st.session_state.chat_messages.append({"role": "assistant", "content": fin_text})
                            st.session_state.is_dialogue_finished = True
                            st.rerun()
                        else:
                            # --- 2B. 対話継続時は文脈ブリッジ型の話題移行ロジックで次の質問を1つだけ生成 ---
                            prompt_to_send = user_input
                            turn_count = st.session_state.topic_turn_count
                            facet_type_counts = st.session_state.analysis_status.get("facet_type_counts", {})
                            priority_order = ["Openness", "Agreeableness", "Conscientiousness", "Neuroticism", "Extraversion"]

                            zero_traits = [t for t in priority_order if facet_type_counts.get(t, 0) == 0]
                            one_traits = [t for t in priority_order if facet_type_counts.get(t, 0) == 1]

                            # 1周目（0種類の特性が残っている間）は0種類のみを候補にし、全特性が1種類以上になったら1種類のみの特性を候補にする
                            candidate_traits = zero_traits if zero_traits else one_traits

                            total_facet_types = sum(facet_type_counts.values())
                            gained_facets = total_facet_types - st.session_state.facets_snapshot_at_switch

                            # すでに2種類以上揃った特性は同じ切り口の質問を繰り返さないようブレーキをかける
                            trait_avoid_examples = {
                                "Extraversion": "休日の過ごし方や人との過ごし方",
                                "Agreeableness": "人への合わせ方や相談の乗り方",
                                "Conscientiousness": "事前に調べるか・計画を立てるか・管理方法",
                                "Neuroticism": "緊張や不安・気持ちの切り替え",
                                "Openness": "新しいことへの挑戦や開拓",
                            }
                            satisfied_avoid_hints = [
                                f"【{TRAIT_LABELS[t]}】（{trait_avoid_examples[t]}）"
                                for t in priority_order if facet_type_counts.get(t, 0) >= 2
                            ]
                            avoid_note = (
                                f"\n★重複回避の重要指示: {'、'.join(satisfied_avoid_hints)} についてはすでに十分な話が聞けているため、"
                                f"これらと同じような質問（例：「〜も事前に調べますか？」など）はもう繰り返さないでください。"
                                if satisfied_avoid_hints else ""
                            )

                            # 強制転換すべき条件
                            force_switch = (
                                len(candidate_traits) > 0 and (
                                    turn_count >= 4  # 同じ話題で4往復に達したら必ず橋渡し転換
                                    or (turn_count >= 2 and gained_facets >= 2)  # この話題で2種類以上取れたら2往復で次へ
                                    or (turn_count >= 2 and len(zero_traits) > 0 and gained_facets >= 1)  # 0種類の特性が残っている間は1種類取れたら次へ
                                )
                            )
                            # ソフト誘導すべき条件（強制ではないが、会話が途切れたら自然に次の話題候補へ移るよう促す）
                            soft_nudge = (turn_count == 2 and not force_switch and len(candidate_traits) > 0)

                            if force_switch:
                                candidates_text = build_candidate_topics_text(
                                    candidate_traits,
                                    st.session_state.used_question_patterns
                                )
                                round_note = (
                                    "※なお、後半の話題候補はこれまでと別の日常場面から新しい切り口を引き出すためのものです。過去の会話と質問が被らないよう配慮してください。\n"
                                    if not zero_traits else ""
                                )
                                prompt_to_send = (
                                    f"【相手の発言】: {user_input}\n\n"
                                    f"【システム指示: 自然な橋渡しによる話題の移行】\n"
                                    f"以下の【まだ十分に聞けていない話題候補】の中から、**直前の相手の発言内容（キーワード・場面・行動傾向）から一番違和感なく自然に連想・接続できるもの**を1つだけ選んで、次の話題へ移ってください。\n\n"
                                    f"【話題候補】\n{candidates_text}\n\n"
                                    f"【自然な会話にするための厳守ルール】\n"
                                    f"1. 相手の発言に対する自然なリアクション（1文）を返す。\n"
                                    f"2. ❌「そういえば、」「ところで、」「話は変わりますが、」だけで前の話をぶった切って別の質問をしないこと。\n"
                                    f"   ✅ 必ず直前の発言の要素を橋渡し（クッション）にして繋げること。\n"
                                    f"   （例：「〜という普段の選び方で言うと、…」「一人で楽しむのも良さそうですが、逆に友達といる時は…」「そういう事前確認とは反対に、予想外のハプニングが起きた時は…」）\n"
                                    f"3. 候補の「切り口の例」をそのまま棒読みコピーせず、直前の会話の流れに馴染む自分の言葉に言い換えること。\n"
                                    f"{round_note}"
                                    f"4. 質問は選んだ新しい話題について**1つだけ**。全体で2〜3文のシンプルで自然な雑談にしてください。"
                                    f"{avoid_note}"
                                )
                                st.session_state.topic_turn_count = 0
                                st.session_state.facets_snapshot_at_switch = total_facet_types
                            elif soft_nudge:
                                candidates_text = build_candidate_topics_text(
                                    candidate_traits,
                                    st.session_state.used_question_patterns
                                )
                                prompt_to_send = (
                                    f"{user_input}\n\n"
                                    f"【システム参考情報（強制ではありません）】\n"
                                    f"現在の話題が一区切りつきそうであれば、以下の【まだ聞けていない話題候補】の中から"
                                    f"直前の会話と自然に繋がりそうなものを1つ選び、相手の発言を橋渡し（クッション）にして"
                                    f"話を広げてみてください（まだ今の話が盛り上がりそうなら無理に変えなくて構いません）。\n"
                                    f"{candidates_text}"
                                    f"{avoid_note}"
                                )
                                st.session_state.topic_turn_count += 1
                            else:
                                # 通常ターンでも「対象だけ変えた同質の質問」を防止する
                                same_core_guard = (
                                    "\n※直前の質問と質問の核（例: 事前に調べるか、計画を立てるか）が同じで対象・場面だけを変えた質問はせず、"
                                    "相手の回答を踏まえて別の側面や別の日常行動へ自然に話を展開してください。"
                                )
                                prompt_to_send = f"{user_input}\n\n【システム参考情報】{avoid_note}{same_core_guard}"
                                st.session_state.topic_turn_count += 1

                            try:
                                response_text = send_message_with_retry(
                                    st.session_state.gemini_chat_session,
                                    prompt_to_send,
                                    max_retries=1
                                )
                                st.markdown(response_text)
                                st.session_state.chat_messages.append({"role": "assistant", "content": response_text})

                                with open("chat_log_temp.txt", "w", encoding="utf-8") as f:
                                    for m in st.session_state.chat_messages:
                                        role_name = "AI" if m["role"] == "assistant" else "あなた"
                                        f.write(f"[{role_name}]\n{m['content']}\n\n")
                            except Exception as e:
                                st.error("エラーが発生しました。数十秒待ってから再度送信してください。詳細: " + str(e))
                                st.stop()

elif st.session_state.step == 'result_score_only':
    st.title("📊 評価アンケート")
    st.subheader("第1段階：性格特性スコアの評価")

    res = st.session_state.pipeline_result
    if res is None:
        st.error("結果データがありません。対話画面から再度お試しください。")
        st.stop()

    TRAIT_LABELS = {
        "Extraversion": "外向性",
        "Agreeableness": "協調性",
        "Conscientiousness": "誠実性",
        "Neuroticism": "神経症傾向",
        "Openness": "開放性",
    }

    scores = res.get("step6_trait_scores", {})

    st.markdown("""
    **【説明文】**  
    対話内容から推定した5つの性格特性のスコアをご確認ください。  
    まずは、スコアの数値だけを見て、以下の質問にお答えください。
    """)

    # --- スコア表示（横5列） ---
    st.subheader("【推定スコア（1〜7点）】")
    cols = st.columns(5)
    for i, (trait_key, label) in enumerate(TRAIT_LABELS.items()):
        score = scores.get(trait_key, "-")
        cols[i].metric(label, f"{score} / 7点" if isinstance(score, (int, float)) else score)

    st.divider()

    # --- 設問 ---
    st.markdown("### 【設問】")
    
    SCALE_MATCH = [
        "全く一致していない",
        "あまり一致していない",
        "どちらともいえない",
        "ある程度一致している",
        "非常によく一致している"
    ]
    SCALE_AGREE = [
        "全く納得できない",
        "あまり納得できない",
        "どちらともいえない",
        "ある程度納得できる",
        "非常に納得できる"
    ]

    ans_q1 = st.radio(
        "Q1. 推定された性格特性のスコアは、普段のご自身の性格とどの程度一致していると感じますか？",
        SCALE_MATCH,
        index=2,
        horizontal=True,
        key="pre_q1"
    )

    ans_q2 = st.radio(
        "Q2. 推定された性格特性のスコアについて、どの程度納得できますか？",
        SCALE_AGREE,
        index=2,
        horizontal=True,
        key="pre_q2"
    )

    if st.button("回答を送信して、詳しい根拠を見る ➔", type="primary"):
        # 1〜5の数値に変換して保存
        q1_num = SCALE_MATCH.index(ans_q1) + 1
        q2_num = SCALE_AGREE.index(ans_q2) + 1
        st.session_state.survey_pre = {
            "q1": q1_num,
            "q2": q2_num,
            "q1_text": ans_q1,
            "q2_text": ans_q2
        }
        st.session_state.step = 'result_with_explanation'
        st.rerun()

elif st.session_state.step == 'result_with_explanation':
    st.title("📊 評価アンケート")
    st.subheader("第2段階：性格特性ごとの評価")

    res = st.session_state.pipeline_result
    if res is None:
        st.error("結果データがありません。対話画面から再度お試しください。")
        st.stop()

    TRAIT_LABELS = {
        "Extraversion": "外向性",
        "Agreeableness": "協調性",
        "Conscientiousness": "誠実性",
        "Neuroticism": "神経症傾向",
        "Openness": "開放性",
    }

    scores = res.get("step6_trait_scores", {})
    details = res.get("step6_details", {})

    st.markdown("""
    **【説明文】**  
    続いて、各性格特性のスコアの推定理由をご確認ください。  
    5つの性格特性それぞれについて、スコアとその判断理由を踏まえ、推定結果にどの程度納得できるかをお答えください。また、そのように評価した理由も選択してください。
    """)

    # --- スコア再掲 ---
    st.subheader("【推定スコア（1〜7点）】")
    cols = st.columns(5)
    for i, (trait_key, label) in enumerate(TRAIT_LABELS.items()):
        score = scores.get(trait_key, "-")
        cols[i].metric(label, f"{score} / 7点" if isinstance(score, (int, float)) else score)

    st.divider()

    # --- 詳細根拠（全体のまとめ ＆ 各特性タブ） ---
    explanation = res.get("step7_explanation", "")
    if explanation:
        st.markdown("### 📝 全体のまとめ")
        st.markdown(
            f'<div style="background-color:#f4f6f9;color:#1a1a1a;padding:18px;'
            f'border-radius:5px;border-left:5px solid #0066cc;font-size:1.1em;'
            f'line-height:1.6;">{explanation}</div>',
            unsafe_allow_html=True
        )
        st.write("")
        st.divider()

    st.markdown("### 📋 各特性の詳細な根拠")
    tab_keys = list(TRAIT_LABELS.keys())
    tabs = st.tabs([TRAIT_LABELS[k] for k in tab_keys])

    for tab, trait_key in zip(tabs, tab_keys):
        with tab:
            detail = details.get(trait_key, {})
            facets = detail.get("facets", {})
            if detail.get("observed_facets_count", 0) == 1 and facets:
                st.caption("※この特性は1種類の下位因子に基づく推定のため、観測件数に応じた控えめな補正を行っています。")
            if not facets:
                st.write("対話ログから、この特性に関連する具体的な行動や発言は観察されませんでした。")
            else:
                for facet_name, facet_data in facets.items():
                    st.markdown(f"**Facet（下位因子）: {facet_name}**")
                    for cluster in facet_data.get("clusters", []):
                        ev = cluster.get("canonical_evidence", "")
                        reason = cluster.get("reason", "")
                        strength = cluster.get("strength", "")
                        confidence = cluster.get("confidence", "")
                        if ev:
                            st.write(f"- 根拠となった発言・行動: 「{ev}」")
                        if reason:
                            st.write(f"  → 判断の理由: {reason}")
                        if strength or confidence:
                            st.write(f"  （強度: {strength} / 確信度: {confidence}）")

    st.divider()

    # --- 各特性の評価設問（5特性それぞれ） ---
    st.markdown("### 【設問】")
    st.caption("外向性・協調性・誠実性・神経症傾向・開放性のそれぞれについて以下にお答えください。")

    SCALE_AGREE = [
        "全く納得できない",
        "あまり納得できない",
        "どちらともいえない",
        "ある程度納得できる",
        "非常に納得できる"
    ]

    REASON_OPTIONS = [
        "普段の自分の性格や行動とよく一致している",
        "対話で話した内容が、スコアや判断理由に適切に反映されている",
        "判断理由が具体的で、説得力がある",
        "一部は当てはまっているが、当てはまらない部分もある",
        "普段の自分と比べて、スコアが高すぎると感じる",
        "普段の自分と比べて、スコアが低すぎると感じる",
        "特定の場面や話題に偏った判断で、普段の自分を十分に表していない",
        "自分が話した内容を、意図とは異なる意味に解釈している",
        "判断理由とスコアの関係に納得できない",
        "今回の対話では、この性格特性について十分に話せなかった",
        "自分でもこの性格特性についてよくわからず、評価が難しい"
    ]

    trait_evaluations = {}

    for trait_key, trait_label in TRAIT_LABELS.items():
        t_score = scores.get(trait_key, "-")
        st.markdown(f"#### ■ {trait_label}（推定スコア: {t_score} / 7点）")
        
        ans_rating = st.radio(
            f"Q1. 【{trait_label}】について、推定されたスコアとその判断理由に、どの程度納得できますか？",
            SCALE_AGREE,
            index=2,
            horizontal=True,
            key=f"rating_{trait_key}"
        )
        rating_num = SCALE_AGREE.index(ans_rating) + 1
        
        selected_reasons = st.multiselect(
            "Q2. そのように評価した理由として、当てはまるものをすべて選んでください。（複数選択可）",
            REASON_OPTIONS,
            key=f"reason_{trait_key}"
        )
        
        # データベース保存用にカンマ区切り文字列化
        reason_str = "、".join(selected_reasons) if selected_reasons else ""
        trait_evaluations[trait_key] = {
            "rating": rating_num,
            "rating_text": ans_rating,
            "reason": reason_str,
            "reason_list": selected_reasons
        }
        st.write("")

    st.divider()

    if st.button("最終評価を送信して実験を終了する", type="primary"):
        # データベース（CSVおよびGoogleスプレッドシート）に一括保存
        subject_id = st.session_state.get("subject_id", "unknown")
        survey_pre = st.session_state.get("survey_pre", {"q1": 3, "q2": 3})
        # 5特性の平均納得度を post_q3 にセット（既存ヘッダー構造との完全互換性を維持）
        avg_rating = sum(t["rating"] for t in trait_evaluations.values()) / max(len(trait_evaluations), 1)
        survey_post = {"q3": round(avg_rating, 2)}
        
        try:
            database.save_experiment_results(
                subject_id=subject_id,
                estimated_scores=scores,
                survey_pre=survey_pre,
                survey_post=survey_post,
                trait_evaluations=trait_evaluations
            )
            st.session_state.step = 'all_completed'
            st.rerun()
        except Exception as e:
            st.error(f"データの保存中にエラーが発生しました: {e}")
            st.session_state.step = 'all_completed'
            st.rerun()

elif st.session_state.step == 'all_completed':
    st.title("🎉 実験終了")
    st.success("すべてのアンケートへのご回答ありがとうございました！")
    st.markdown(f"**参加者ID**: `{st.session_state.get('subject_id', 'unknown')}`")
    st.markdown("""
    以上でアンケートは終了です。  
    ご協力いただき、誠にありがとうございました！  
    
    この画面を閉じて終了してください。
    """)
