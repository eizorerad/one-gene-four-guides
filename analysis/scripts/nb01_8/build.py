"""House nb01_6b pattern: one code source, marked prose blocks, string-only translations."""
import ast
import hashlib
import json
from pathlib import Path
import re
import nbformat
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAME='01_8_guide_offtarget_atlas.ipynb'
ORDER=['intro','[setup]','method','[calculate]','[atlas]','composition','[gc]','[null]','response','[response]',
       'extra','[extra]','[guide_functions]','GUIDES','conclusion','[conclusion]','sources']


def split_code(text):
    p=re.split(r'(?m)^# %% \[(\w+)\]\n',text)
    assert not p[0].strip()
    return {p[i]:p[i+1].strip()+'\n' for i in range(1,len(p),2)}


def split_prose(path):
    p=re.split(r'(?m)^<!-- (\w+) -->\n',path.read_text())
    assert not p[0].strip()
    return {p[i]:p[i+1].strip()+'\n' for i in range(1,len(p),2)}


def check_code(a,b):
    def visit(x,y):
        assert type(x)==type(y)
        if isinstance(x,ast.Constant) and isinstance(x.value,str):
            if x.value!=y.value: assert re.search('[Ѐ-ӿ]',y.value)
        elif isinstance(x,ast.AST):
            for f in x._fields:visit(getattr(x,f),getattr(y,f))
        elif isinstance(x,list):
            assert len(x)==len(y)
            for u,v in zip(x,y):visit(u,v)
        else:assert x==y
    visit(ast.parse(a),ast.parse(b))


def main():
    code=split_code((HERE/'code.py').read_text()); replacements=json.loads((HERE/'strings_ru.json').read_text())
    for old in replacements:
        assert ''.join(code.values()).count(old)==1, f'translation key must occur once: {old}'
    russian={}
    for key,text in code.items():
        for old,new in replacements.items(): text=text.replace(old,new)
        russian[key]=text
    check_code(''.join(code.values()),''.join(russian.values()))
    for language,directory,cells in [('ru',ROOT/'notebooks',russian),('en',ROOT/'notebooks/eng',code)]:
        prose=split_prose(HERE/f'prose_{language}.md');out=[]
        for token in ORDER:
            if token=='GUIDES':
                title='Все guides: последовательность, альтернативные места, ответ' if language=='ru' else 'Every guide: sequence, alternative sites and response'
                out.append(nbformat.v4.new_markdown_cell('## '+title))
                import csv
                with (ROOT/'results/runs/20260929T215332Z_notebook01_6/guide_features.csv').open() as f:
                    genes=sorted({r['gene'] for r in csv.DictReader(f)})
                for gene in genes:
                    out += [nbformat.v4.new_markdown_cell('### '+gene),nbformat.v4.new_code_cell(f'show_gene({gene!r})')]
            elif token.startswith('['):out.append(nbformat.v4.new_code_cell(cells[token[1:-1]]))
            else:out.append(nbformat.v4.new_markdown_cell(prose[token]))
        nb=nbformat.v4.new_notebook(cells=out,metadata={'kernelspec':{'display_name':'Python 3 (ogfg)','language':'python','name':'python3'},
                                                        'language_info':{'name':'python'},'language':language})
        for i,c in enumerate(nb.cells): c.id=hashlib.sha256(f'{language}:{i}:{c.source}'.encode()).hexdigest()[:12]
        nbformat.write(nb,directory/NAME)
    print('Built both language copies')
if __name__=='__main__':main()
