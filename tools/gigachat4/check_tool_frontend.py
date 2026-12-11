"""Compare GCML prompt rendering against the pinned author template, without GPU loading."""
import argparse, copy, json, subprocess
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson']=lambda v,**kw:json.dumps(v,**kw)
    def fail(s): raise ValueError(s)
    env.globals['raise_exception']=fail
    root=Path(__file__).resolve().parents[2]
    template=env.from_string((root/'docs/internal/models/gigachat4/references/GigaChat4-37B-A4B__chat_template.jinja').read_text(encoding='utf-8'))
    tool={'type':'function','function':{'name':'read_file','description':'Читает файл.','parameters':{'type':'object','properties':{'path':{'type':'string','description':'Путь к файлу'},'limit':{'type':'integer'}},'required':['path'],'additionalProperties':False}}}
    base={'tools':[tool], 'messages':[{'role':'user','content':'Прочитай файл.'}], 'reasoning':True}
    cases=[base]
    for spec in [{'type':'array','items':{'type':'string'}},{'enum':['a','b'],'type':'string'}, {'anyOf':[{'type':'string'},{'type':'null'}]}, {'type':['number','null']}, {'$ref':'#/$defs/number'}, {'type':'object','additionalProperties':{'type':'integer'}}]:
        c=copy.deepcopy(base); c['tools'][0]['function']['parameters']['properties']['extra']=spec
        c['tools'][0]['function']['parameters']['$defs']={'number':{'type':'number'}}
        cases.append(c)
    calls=[{'id':'one','type':'function','function':{'name':'read_file','arguments':{'path':'данные.csv','limit':7}}}, {'id':'two','type':'function','function':{'name':'read_file','arguments':{'path':'ещё.csv'}}}]
    history=copy.deepcopy(base)
    history['messages'] += [{'role':'assistant','content':'Проверю.','reasoning_content':'Нужны данные.','tool_calls':calls}, {'role':'tool','tool_call_id':'two','content':'второй файл'}, {'role':'tool','tool_call_id':'one','content':'первый файл'}]
    cases += [history, dict(history, reasoning=False)]
    system=copy.deepcopy(base);system['messages'].insert(0,{'role':'system','content':'Помощник.'});cases.append(system)
    results=[]
    for i,c in enumerate(cases):
        path=a.output/f'{i:02d}.json';path.write_text(json.dumps(c,ensure_ascii=False),encoding='utf-8')
        expected=template.render(**c,add_generation_prompt=True,bos_token='<s>',eos_token='</s>')
        r=subprocess.run([str(a.native),str(a.model),'request',str(path)],capture_output=True,check=True)
        actual=Path(str(path)+'.rendered').read_text(encoding='utf-8')
        (a.output/f'{i:02d}.expected').write_text(expected,encoding='utf-8')
        if actual!=expected:
            import difflib
            print(''.join(difflib.unified_diff(expected.splitlines(True),actual.splitlines(True))))
            raise AssertionError(f'Author template mismatch case {i}')
        results.append({'case':i,'tokens':len(json.loads(r.stdout)),'exact':True})
    (a.output/'result.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(f'PASS {len(results)} GCML author-template comparisons')
if __name__=='__main__':main()
