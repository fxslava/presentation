"""Generate the bilingual LongBench v1 evidence sheets from the supplied subset rows."""
import csv
from io import BytesIO
from reportlab.lib.pagesizes import A4
from decimal import Decimal
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

NAVY, TEAL, MUTED, ORANGE = "#162D43", "#00796E", "#516577", "#9B470A"


def subset_rows():
    with open("longbench-v1.csv", encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len({r["subset"] for r in rows}) == len(rows) == 21
    assert sum(bool(r["e8"]) for r in rows) == 18
    assert sum(r["condition"].startswith("SWA") for r in rows) == 8
    for n, key, expected in [(4,"baseline","61.74"),(4,"lm4","61.74"),(4,"e8","59.30"),
                             (9,"baseline","56.62"),(9,"e8","55.15")]:
        avg = sum(Decimal(r[key]) for r in rows[:n])/n
        assert f"{avg:.2f}" == expected
    return rows


def publish():
    rows = subset_rows()
    for lang in ["EN","RU"]:
        render(rows, lang)


def render(rows, lang, appendix=False):
    ru = lang == "RU"
    def tr(en, russian):
        return russian if ru else en
    def score(num):
        return (num.replace(".", ",") if ru else num) or "—"
    stem = "LongBench-v1-" + lang
    title = tr("LongBench v1   /   Partial E8 results","LongBench v1   /   Промежуточные результаты E8")
    if appendix:
        title = tr("Appendix A. LongBench v1 results", "Приложение А. Результаты LongBench v1")
    intro = tr("E8 results cover 18 of 21 subsets. The baseline uses FP16 with ACLGraph. Scores follow the reported metric for each row. Δ is E8 minus baseline in score points. A dash indicates missing data or an invalid comparison.",
               "Для E8 доступны результаты по 18 из 21 набора. Базовый вариант — FP16 с ACLGraph. В каждой строке указана исходная метрика. Δ — разность оценок E8 и базового варианта в баллах. Прочерк означает отсутствие данных или несопоставимость оценок.")
    heads = tr(["Subset","Metric","n","FP16","LM4","E8","Δ E8","Run"],
               ["Набор","Метрика","n","FP16","LM4","E8","Δ E8","Режим"])
    notes = [
        tr("**QA averages.** The first four rows average 61.74 / 61.74 / 59.30 F1 for FP16 / LM4 / E8. Across nine QA subsets, mean F1 was 56.62 for FP16 and 55.15 for E8. The supplied summary lists 61.77 for four-row LM4 and 56.08 for nine-row FP16. These recalculations use equal weights. DuReader used streaming prefill, so the nine-row gap cannot isolate E8 quality.",
           "**Средние оценки.** По первым четырём строкам средний F1 для FP16 / LM4 / E8 равен 61,74 / 61,74 / 59,30. По девяти наборам вопросов средний F1 равен 56,62 для FP16 и 55,15 для E8. В исходной сводке указаны 61,77 для LM4 по четырём строкам и 56,08 для FP16 по девяти. При пересчёте веса равны. Из-за потокового режима DuReader разность средних не позволяет выделить влияние E8."),
        tr("**SWA** marks E8 runs with swa_sink_prefill, 128 sink tokens and a 256-token window. The mask can hide examples and passages. LSHT scored 50% without the mask and 22% with it. On LCC and RepoBench-P, conversational output averaging roughly 1,988 characters may reduce first-line edit similarity.",
           "**SWA** обозначает режим E8 swa_sink_prefill с сохранением первых 128 токенов и окном в 256 токенов. Маска может скрыть примеры и фрагменты. На LSHT без маски получено 50%, с маской — 22%. На LCC и RepoBench-P развёрнутые ответы длиной около 1 988 символов могли снизить сходство первой строки с эталоном."),
        tr("**Run conditions.** The four summarization tasks used a 768-token output limit instead of 128. E8 DuReader also used 768. NarrativeQA covers inputs up to 64K. Chinese retrieval used a newer parser and chat template for E8, so no delta is shown. No Step-2 collapse loops were reported (Bang(!) = 0).",
           "**Условия.** Для четырёх задач суммаризации лимит ответа увеличен со 128 до 768 токенов. Для E8 на DuReader лимит также составил 768. NarrativeQA охватывает входы до 64K. Для поиска на китайском языке в E8 изменились парсер и шаблон чата, поэтому разность не указана. Зацикливаний на шаге 2 не зарегистрировано (Bang(!) = 0).")
    ]
    notes.append(tr("**DuReader timing.** Under SWA, mean time to first token was 28,513.1 ms, prefill throughput was 353.7 tokens/s and median time per output token was 40.8 ms. The LSHT result was verified with vllm_api_general_chat.",
                    "**DuReader.** В режиме SWA среднее время до первого токена составило 28 513,1 мс, скорость обработки — 353,7 токена/с, медианное время на выходной токен — 40,8 мс. Результат LSHT проверен с помощью vllm_api_general_chat."))
    target = BytesIO() if appendix else stem+".pdf"
    doc = Canvas(target, pagesize=A4 if ru and appendix else (595,842), initialFontName="Arial")
    doc.setTitle(title)
    def label(x,y,t,col=NAVY,bold=False,size=9.4,right=False):
        doc.setFillColor(HexColor(col))
        doc.setFont("Arial-Bold" if bold else "Arial",size)
        (doc.drawRightString if right else doc.drawString)(x,y,t)
    def para(t,y):
        pieces = t.split("**")
        if len(pieces)==3:
            t=pieces[0]+"<b>"+pieces[1]+"</b>"+pieces[2]
        obj=Paragraph(t,ParagraphStyle("p",fontName="Arial",fontSize=9.9,leading=12.7,textColor=HexColor(NAVY)))
        y-=obj.wrap(503 if appendix else 511,842)[1]
        obj.drawOn(doc,margin if appendix else 42,y)
        return y-9
    if appendix:
        margin = 46 if ru else 45
        doc.setStrokeColor(HexColor("#C9D8E3"))
        doc.setLineWidth(0.65)
        doc.line(margin, 794 if ru else 796, 595-margin, 794 if ru else 796)
        doc.line(margin, 43 if ru else 44, 595-margin, 43 if ru else 44)
        label(margin, 806 if ru else 808, tr("ASCEND    /    KV CACHE","ASCEND    /    ИССЛЕДОВАНИЕ KV-КЭША"),TEAL,True,9)
        label(549 if not ru else 393,806 if ru else 808,tr("11    /    TASK QUALITY","11     КАЧЕСТВО ОТВЕТОВ"),MUTED,True,9,right=not ru)
        label(margin,26,tr("ENGINEERING PROPOSAL     /     VQ (E8)  +  KVarN  +  MFlashKV",
                           "ТЕХНИЧЕСКОЕ ПРЕДЛОЖЕНИЕ     /     TURBOQUANT  /  VQ (E8)  +  KVarN  +  MFlashKV"),MUTED,True,9 if ru else 8.8)
        label(514 if ru else 512.5,26,tr("11   /   12","11  /  12"),TEAL,True,9)
        label(margin,752,title,NAVY,True,22 if ru else 23)
    else:
        label(42,807,"ASCEND    /    KV CACHE",TEAL,True)
        label(553,807,tr("QUALITY SUPPLEMENT","ПРИЛОЖЕНИЕ   /   КАЧЕСТВО"),MUTED,True,right=True)
        label(42,762,title,NAVY,True,19)
    y=para(intro,737 if appendix else 750)-4
    lines=[("## " if appendix else "# ")+title,"",intro,"","| "+" | ".join(heads)+" |","|---|---|---:|---:|---:|---:|---:|---|"]
    if appendix:
        doc.saveState()
        # Align the table with the body margins while retaining the column proportions.
        doc.translate(margin, 0)
        doc.scale((595 - 2*margin)/511, 1)
        doc.translate(-42, 0)
    for i,r in enumerate([None]+rows):
        if r:
            delta="—"
            if r["e8"] and r["condition"]!="Parser":
                diff=Decimal(r["e8"])-Decimal(r["baseline"])
                delta=score(f"{diff:+.2f}" if diff else "0.00")
            cells=[r["subset"],r["metric"],r["n"],score(r["baseline"]),score(r["lm4"]),score(r["e8"]),delta,r["condition"]]
            lines.append("| "+" | ".join(cells)+" |")
        else:
            cells=heads
        doc.setFillColor(HexColor(NAVY if not i else "#F1F6F9" if i%2 else "#FFFFFF"))
        doc.rect(42,y-18,511,18,fill=1,stroke=0)
        if i in (5,10,14,17,20):
            doc.setStrokeColor(HexColor("#BDD1DD"))
            doc.line(42,y,553,y)
        for j,(x,t) in enumerate(zip([47,160,262,316,369,420,479,494],cells)):
            col="#FFFFFF" if not i else TEAL if j==5 else ORANGE if j==7 and t.startswith("SWA") else NAVY
            label(x,y-12.4,t,col,not i or j==5,9.1,2<=j<=6)
        y-=18
    if appendix:
        doc.restoreState()
    y-=15
    for note in notes:
        y=para(note,y)
        lines+=["",note]
    assert y>42,(lang,y)
    if appendix:
        doc.save()
        return target.getvalue(), "\n".join(lines)+"\n"
    doc.setStrokeColor(HexColor("#BDD1DD"))
    doc.line(42,42,553,42)
    label(42,25,tr("SOURCE    /    PROJECT BENCHMARK RESULTS","ИСТОЧНИК    /    РЕЗУЛЬТАТЫ ИСПЫТАНИЙ ПРОЕКТА"),MUTED,True,8.5)
    label(553,25,"1   /   1",TEAL,True,right=True)
    doc.save()
    Path(stem+".md").write_text("\n".join(lines)+"\n",encoding="utf8")


def add_appendix(doc, lang):
    """Assemble one proposal with its results in both file formats."""
    import pymupdf as fitz

    assert len(doc) == 8
    stem = f"Proposal-{lang}"
    md = Path(stem + ".md")
    pages = md.read_text(encoding="utf8").strip().split("\n---\n")
    import glossary
    import plan_pages
    assert len(pages) == 12
    content, appendix = render(subset_rows(), lang, appendix=True)
    assert pages[10].strip().startswith(appendix.splitlines()[0])
    pages[10] = appendix
    plan = plan_pages.render(pages[8:10],lang=="RU")
    for part in (plan,content, glossary.render(pages[11], lang=="RU")):
        with fitz.open(stream=part,filetype="pdf") as tail:
            doc.insert_pdf(tail)
    glossary.navigation(doc, lang=="RU")
    titles = [p.strip().splitlines()[0].lstrip("# ") for p in pages]
    doc.set_toc([[1, t, i] for i,t in enumerate(titles,1)])
    doc.set_metadata({**doc.metadata, "title": titles[0], "author":"Ascend KV engineering proposal"})
    page = doc[2]
    phrase = "Приложение А" if lang == "RU" else "Appendix A"
    link, = page.search_for(phrase)
    page.insert_link({"kind":fitz.LINK_GOTO,"from":link, "page":10, "to":fitz.Point(0,0)})
    doc.save(stem + ".pdf",garbage=4,deflate=True)
    md.write_text("\n\n---\n\n".join(p.strip() for p in pages)+"\n", encoding="utf8")
