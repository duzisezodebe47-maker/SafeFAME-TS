"""Create the independent Word report from verified CSVs and figures only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

HERE=Path(__file__).resolve().parent
REPOSITORY='https://github.com/duzisezodebe47-maker/SafeFAME-TS'


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def node(tag,value=None):
    item=OxmlElement(tag)
    if value is not None:item.set(qn('m:val'),str(value))
    return item


def math_parts(parent,parts):
    if isinstance(parts,(str,tuple)):parts=[parts]
    for part in parts:
        if isinstance(part,str):
            r=node('m:r');pr=node('m:rPr');pr.append(node('m:nor',1));pr.append(node('m:lit',1));r.append(pr)
            fonts=OxmlElement('w:rPr');names=OxmlElement('w:rFonts')
            names.set(qn('w:ascii'),'Cambria Math');names.set(qn('w:hAnsi'),'Cambria Math');names.set(qn('w:eastAsia'),'SimSun')
            fonts.append(names);r.append(fonts);t=node('m:t');t.text=part;t.set(qn('xml:space'),'preserve');r.append(t);parent.append(r)
            continue
        kind,*args=part
        if kind in ('sub','sup','frac'):
            el=node({'sub':'m:sSub','sup':'m:sSup','frac':'m:f'}[kind])
            tags={'sub':('m:e','m:sub'),'sup':('m:e','m:sup'),'frac':('m:num','m:den')}[kind]
            for tag,content in zip(tags,args):
                child=node(tag);math_parts(child,content);el.append(child)
        elif kind=='sqrt':
            el=node('m:rad');pr=node('m:radPr');pr.append(node('m:degHide',1));el.append(pr);el.append(node('m:deg'))
            child=node('m:e');math_parts(child,args[0]);el.append(child)
        elif kind=='sum':
            el=node('m:nary');pr=node('m:naryPr');pr.append(node('m:chr','∑'));pr.append(node('m:limLoc','undOvr'));el.append(pr)
            for tag,content in zip(('m:sub','m:sup','m:e'),args):
                child=node(tag);math_parts(child,content);el.append(child)
        else:raise ValueError(kind)
        parent.append(el)


def build(folder,output,commit):
    verification=json.loads((folder/'verification.json').read_text(encoding='utf-8'))
    assert verification['status']=='PASS_INDEPENDENT_RECOMPUTATION'
    for name,digest in verification['output_sha256'].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name
    groups=rows(folder/'groups.csv');curves=rows(folder/'retention.csv');thresholds=rows(folder/'thresholds.csv')

    def group(h,d='all',c='all',model='SelectedNumeric'):
        return next(r for r in groups if int(r['horizon'])==h and r['disagreement_group']==d and r['change_group']==c and r['model']==model)

    def curve(h,method,model,coverage=.5):
        return next(r for r in curves if int(r['horizon'])==h and r['method']==method and r['model']==model and abs(float(r['requested_coverage'])-coverage)<1e-9)

    def number(value):return f'{float(value):.6f}'

    def improvement(h,d,c,metric):
        base=float(group(h,d,c)[metric]);fusion=float(group(h,d,c,'DirectFusion')[metric])
        return (1-fusion/base)*100

    doc=Document();sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.7);sec.bottom_margin=Cm(1.6);sec.left_margin=Cm(2);sec.right_margin=Cm(2)
    sec.footer_distance=Cm(.65)
    for border in list(doc.styles.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    for name,size,font in [('Normal',11,'SimSun'),('Title',19,'SimHei'),('Heading 1',15,'SimHei'),('Heading 2',12,'SimHei')]:
        st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
        st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),font)
        st.paragraph_format.line_spacing=1.13;st.paragraph_format.space_after=Pt(6)
        st.paragraph_format.space_before=Pt(0 if name in ('Normal','Title') else 8)
        st.paragraph_format.keep_with_next=name!='Normal'
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=footer.add_run();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');r._r.addnext(field)
    doc.core_properties.title='SafeFAME-TS期末拓展 模型分歧与变化幅度'
    doc.core_properties.author='朱梓轩';doc.core_properties.subject='冻结预测的事后探索分析'

    def paragraph(text,style=None,size=None):
        p=doc.add_paragraph(style=style);r=p.add_run(text)
        if size:r.font.size=Pt(size)
        return p

    def heading(text):return paragraph(text,'Heading 1')

    def note(text):
        p=paragraph(text,size=9);p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(7)
        return p

    def equation(parts):
        p=doc.add_paragraph();p.paragraph_format.keep_together=True;p.paragraph_format.space_after=Pt(7)
        math=node('m:oMath');math_parts(math,parts);p._p.append(math)

    def link(label,url):
        p=doc.add_paragraph();el=OxmlElement('w:hyperlink')
        el.set(qn('r:id'),doc.part.relate_to(url,RT.HYPERLINK,is_external=True))
        r=OxmlElement('w:r');pr=OxmlElement('w:rPr');color=OxmlElement('w:color');color.set(qn('w:val'),'245A7A');pr.append(color)
        r.append(pr);t=OxmlElement('w:t');t.text=label;r.append(t);el.append(r);p._p.append(el)

    def table(title,columns,data,widths,size=9.5):
        p=paragraph(title,size=10);p.paragraph_format.keep_with_next=True;p.paragraph_format.space_before=Pt(5)
        t=doc.add_table(rows=1,cols=len(columns));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
        for col,width in zip(t.columns,widths):col.width=Cm(width)
        for i,value in enumerate(columns):t.rows[0].cells[i].text=value
        for row in data:
            cells=t.add_row().cells
            for c,value in zip(cells,row):c.text=str(value)
        for ridx,row in enumerate(t.rows):
            trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
            if ridx==0:trpr.append(OxmlElement('w:tblHeader'))
            for cidx,cell in enumerate(row.cells):
                cell.width=Cm(widths[cidx]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcpr=cell._tc.get_or_add_tcPr();fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'E7EEF3' if ridx==0 else ('F7F9FB' if ridx%2==0 else 'FFFFFF'));tcpr.append(fill)
                borders=OxmlElement('w:tcBorders')
                for side in ('top','left','bottom','right'):
                    edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');edge.set(qn('w:color'),'D9D9D9');borders.append(edge)
                tcpr.append(borders);margins=OxmlElement('w:tcMar')
                for side,value in [('top',75),('bottom',75),('left',65),('right',65)]:
                    item=OxmlElement('w:'+side);item.set(qn('w:w'),str(value));item.set(qn('w:type'),'dxa');margins.append(item)
                tcpr.append(margins)
                for p in cell.paragraphs:
                    p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_after=Pt(0)
                    for r in p.runs:r.font.size=Pt(size);r.bold=ridx==0
        return t

    def picture(name,width=16.8):
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(folder/name),width=Cm(width))

    # Page 1: scope, formula, and fixed decision thresholds.
    paragraph('SafeFAME-TS 期末拓展','Title')
    paragraph('模型分歧与干旱变化幅度', 'Heading 1')
    paragraph('朱梓轩  2025112332    独立补充报告 v1    事后探索',size=10)
    paragraph('本拓展检验候选预测分歧能否提示人工复核，以及这一信号在平稳和大幅变化时期是否一致。结果显示，4周分歧提示没有稳定区分能力；12周存在局部信号，但并非始终优于简单历史波动参照，尚不足以作为统一风险提示规则。')
    heading('1 数据与固定分析规则')
    paragraph('仅使用CONUS第14轮的24项原始证据，读取冻结预测与真实值，不重训、不运行旧预测器，不改写已提交v7。分歧候选固定为Last、Ridge、DLinear；评价对象为原选模型SelectedNumeric和文本融合DirectFusion。原选模型在4周为Last，在12周为PatchTST。')
    paragraph('每个起点、每个预测步先计算三候选的总体标准差（ddof=0），再对H步取平均，并乘原训练标准差s恢复为DSCI点：')
    equation([('sub','d','t'),' = ',('frac','s','H'),('sum','h=1','H',
        ('sqrt',[('frac','1','3'),('sum','m=1','3',('sup',['(',('sub','p','m,t,h'),' − ',('sub','μ','t,h'),')'],'2'))]))])
    paragraph('其中p为冻结预测的训练标准化值，μ为三候选的逐步均值。阈值取各任务决策期分歧的第75百分位，采用linear分位方法；d≥阈值记为高分歧。阈值函数不接收标签，测试真值NPY在阈值确定后才加载。')
    trows=[]
    for t in thresholds:
        h=int(t['horizon']);ng=int(group(h,'high')['origins']);n=int(group(h)['origins'])
        trows.append([f'{h}周',t['decision_origins'],number(t['threshold_dsci']),n,ng,f'{100*ng/n:.2f}%'])
    table('表1 决策期阈值与测试期提示数量',['任务','决策起点','阈值 DSCI点','测试起点','高分歧起点','提示占比'],trows,[1.2,2.3,3.6,2.3,3.1,3.9],10)
    note('决策期最后目标日为2024-05-14，测试期最后目标日为2026-09-22；完整目标不得跨段。测试高分歧比例不必等于25%，这里分别为40.83%与42.86%。')
    paragraph('事后变化幅度定义为|预测末周真实DSCI−起点前最后已观测DSCI|；≥20点为大变化，否则为较平稳。真实变化只用于事后检验，不进入分歧计算、阈值或提示。MSE、MAE均沿用原训练标准化尺度，按每起点H步等权计算。')

    # Page 2: all-test, high/low, and cross-classified MSE/MAE.
    heading('2 分组误差与变化情景').paragraph_format.page_break_before=True
    data=[]
    for h in (4,12):
        for d,label in [('all','全体'),('low','低分歧'),('high','高分歧')]:
            a,b=group(h,d),group(h,d,model='DirectFusion')
            data.append([f'{h}周',label,a['origins'],number(a['mse']),number(a['mae']),number(b['mse']),number(b['mae'])])
    table('表2 高低分歧组及全测试期误差',['任务','分组','n','原选MSE','原选MAE','融合MSE','融合MAE'],data,[1,1.7,.9,3.05,3.05,3.05,3.05])
    paragraph('4周高分歧组的原选MSE为0.086136，低于低分歧组0.103365，MAE方向相同；12周则高于低分歧组，MSE约为其1.67倍。高分歧并未在两种任务中表现出一致的高风险含义。')
    data=[]
    for h in (4,12):
        for c,clabel in [('stable','平稳'),('large','大变化')]:
            for d,dlabel in [('low','低分歧'),('high','高分歧')]:
                a,b=group(h,d,c),group(h,d,c,'DirectFusion');n=int(a['origins'])
                data.append([f'{h}周',clabel,dlabel,f'{n}{"*" if n<20 else ""}',number(a['mse']),number(a['mae']),number(b['mse']),number(b['mae'])])
    table('表3 分歧与变化幅度交叉分组',['任务','变化','分歧','n','原选MSE','原选MAE','融合MSE','融合MAE'],data,[1.2,1.6,1.4,1.1,2.8,2.8,2.8,2.8],9)
    note('表2、表3来自groups.csv。n按起点统计，重复用于两模型，不能相加作为样本量；*标记n<20，仅作描述性提醒。误差保留六位小数，核验使用未舍入值。')
    paragraph('4周在两种变化情景内，高分歧组的原选MSE分别约为低分歧组的1.09和1.004倍，与总体方向不同。两类分歧组的大变化占比分别为24.49%和35.21%，提示总体比较受样本组成影响，不能仅凭总体均值解释分歧作用。12周在平稳、大变化组内均呈较高误差，但组数仍有限。')

    # Page 3: retain all predeclared levels; provide both metrics at fixed 50%.
    heading('3 保留比例与简单参照').paragraph_format.page_break_before=True
    paragraph('按评分升序保留10%至100%的起点，数量向上取整，平分按origin_index排序。参照为前13周观测波动和1000次随机保留（种子2026），两模型共享嵌套子集。')
    picture('retention.png',15.8)
    note('图1 保留比例与MSE。阴影为随机保留的2.5%—97.5%蒙特卡洛分位，不是置信区间。各面板纵轴范围不同；所有预设比例均展示。来源：retention.csv。')
    data=[]
    for h in (4,12):
        for method,label in [('disagreement','模型分歧'),('volatility13','历史波动'),('random','随机均值')]:
            a,b=curve(h,method,'SelectedNumeric'),curve(h,method,'DirectFusion')
            data.append([f'{h}周',label,a['retained'],number(a['mse']),number(a['mae']),number(b['mse']),number(b['mae'])])
    table('表4 固定保留50%起点时的误差',['任务','保留方法','n','原选MSE','原选MAE','融合MSE','融合MAE'],data,[1.2,2.1,.9,2.95,2.95,2.95,2.95],9.3)
    note('50%是预设曲线中的一个读数，不用于重新挑选阈值。随机行是1000次子集误差均值；全部起点误差应看表2。')
    paragraph('固定保留50%时，两任务原选模型的分歧排序均不及历史波动。九个非全保留读数中，分歧MSE优于波动的数量为4周1/9、12周6/9；这些读数并非独立检验。完整MAE曲线见CSV。')

    # Page 4: condition-specific interpretation and no assertion of causal benefit.
    heading('4 变化情景中的文本融合').paragraph_format.page_break_before=True
    picture('cross_groups.png')
    note('图2 交叉分组的两模型MSE及起点数。平稳指末周变化<20点，大变化指≥20点；*表示n<20。面板纵轴范围不同。来源：groups.csv。')
    data=[]
    for h in (4,12):
        for c,label in [('stable','较平稳'),('large','大变化')]:
            total=group(h,c=c);high=group(h,'high',c)
            data.append([f'{h}周',label,total['origins'],high['origins'],f'{100*int(high["origins"])/int(total["origins"]):.2f}%',f'{improvement(h,"all",c,"mse"):+.3f}%',f'{improvement(h,"all",c,"mae"):+.3f}%'])
    table('表5 两类变化情景中的提示与融合效果',['任务','变化情景','n','高分歧n','提示占比','融合MSE改善','融合MAE改善'],data,[1,2,1.2,1.6,2.3,4.0,3.7],9.5)
    note('改善率=(原选误差−融合误差)/原选误差，正数更优；分母为同任务、同组原选模型。表5由groups.csv派生，真实变化仅在评价后可知。')
    paragraph('文本融合在两任务的大变化组均降低MSE和MAE，但在较平稳组均提高两种误差。这是该批冻结预测的条件性描述，不能据真实变化提前切换模型，也不能将其解释为文本造成改善的因果证据。')
    paragraph('高分歧组内，4周融合MSE上升13.343%、MAE上升7.136%；12周融合MSE下降13.403%，MAE仍上升0.551%。因此“分歧高时加入文本就能缓解风险”也不成立。4周高分歧且大变化仅12起点，12周高分歧且平稳仅15起点，对这些小组不作强结论。')

    # Page 5: concise limitations and exact code/data provenance.
    heading('5 结论边界与复核交付').paragraph_format.page_break_before=True
    paragraph('当前结果不支持上线一个对4周、12周通用的“高分歧即需人工复核”规则。12周可保留为后续研究线索，但尚未建立优于简单波动参照的稳定优势。本拓展没有修改仪表盘，也没有开展真实人工复核或验证人工干预收益。')
    paragraph('分歧标准差度量候选之间的差异，不是校准后的预测不确定性。三候选共享输入且并不独立；12周原选模型PatchTST又不在分歧候选中，因此不能将两任务差异单独归因于预测长度。')
    paragraph('测试期已被多轮研究，本次属于事后探索。重叠窗口和时序相关使232个起点不能视为232次独立实验；阈值只在决策期固定也不能恢复“全新盲测”的性质。20点分组线用于描述，小组计数不足、单一地区及一个随机种子的限制均予保留。')
    paragraph('保留率曲线是假设只保留部分既有预测后的误差，不是实际人工复核策略的绩效。不同保留率存在覆盖损失；蒙特卡洛阴影不表示统计显著性，更不能作为未来精度保证。')
    heading('复核结果')
    paragraph('24项输入逐一匹配固定清单及原封存哈希，分析前后字节未变；4周69个决策起点和120个测试起点、12周61个决策起点和112个测试起点分别核对。起点索引、日期、52周输入、H步目标及训练标准化一致，全测试期指标复算与v7显示值相符。')
    paragraph('独立核验通过232条逐起点记录、36行分组结果及120行保留率结果。分歧用三候选两两差的方差恒等式交叉计算；高低组、变化组及交叉组均能按起点数加权还原全测试期MSE与MAE。原v7文书未改动。')
    heading('GitHub代码与数据位置')
    paragraph(f'仓库：{REPOSITORY}',size=9.5)
    paragraph('本人分支：3218151885-creator',size=10)
    paragraph('新增目录：extensions/final_disagreement/',size=10)
    paragraph(f'代码提交：{commit}',size=9)
    link('代码入口  GitHub 拓展目录  固定提交',f'{REPOSITORY}/tree/{commit}/extensions/final_disagreement')
    paragraph('analyze.py执行只读分析；plot_results.py仅读CSV制图；verify_results.py独立复算；build_report.py生成本文。results目录保存新增CSV、两图及审计记录。运行命令与固定口径见README.md，不需加载模型权重。',size=10)
    note('原证据包来自主控提交65a9a6405556637d8b57f2c34c26daaf9d46bcf7，原登记清单来自07f84c8400bb77622833d3088471bdc9c5dd0b51。二进制证据包不重复提交到本人分支。')
    note('软件：分析Python 3.12.10、NumPy 2.5.3；绘图Matplotlib 3.10.6；文书python-docx 1.2.0。复核通过只代表数值及文件一致，不代表预测方法已获前瞻验证。')
    assert len(doc.tables)==5
    assert len(doc.inline_shapes)==2
    output.parent.mkdir(parents=True,exist_ok=True);doc.save(output)
    print(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE/'results')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--commit',required=True)
    args=parser.parse_args();build(args.results.resolve(),args.output.resolve(),args.commit)
