"""Build native error pages with the existing full-matrix token explorer."""
from html import escape
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / 'depth_attention_20261104'))
from integrate_explorer import old, selector

old.LOADER = '''const response=await fetch('__PACKED__');
if(!response.ok)throw Error('Attention HTTP '+response.status);
const N=D.labels.length,L=D.attention_shape[0];
const flat=new Float32Array(L*N*N), bytes=new Uint8Array(flat.buffer);
const reader=response.body.pipeThrough(new DecompressionStream('gzip')).getReader();
let offset=0;
while(true){
 const {done,value}=await reader.read();
 if(done)break;
 bytes.set(value,offset);
 offset+=value.length;
}
if(offset!==bytes.length)throw Error('Attention shape mismatch');
D.attention=Array.from({length:L},(_,l)=>Array.from({length:N},(_,q)=>flat.subarray((l*N+q)*N,(l*N+q+1)*N)));
document.getElementById('loading')?.remove();
'''


def build(model, entry):
    stem = entry['file']
    path = R / 'explorer' / stem
    data = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    digest = hashlib.sha256()
    size = 0
    with gzip.open(path.with_suffix('.attention.f32.gz'), 'rb') as matrix:
        for chunk in iter(lambda: matrix.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
            size += len(chunk)
    assert digest.hexdigest() == data['attention_sha256']
    assert data['natural_error'] == entry and data['model'] == model
    assert size == 4 * entry['shape'][0] * entry['shape'][1] ** 2
    case = 'yes' if entry['label'] else 'no'
    data['animation_url'] = '#'
    page = old.explorer(data, stem + '.attention.f32.gz', case)
    page = (page.replace('Math.min(6,', 'Math.min(D.attention_shape[0],')
            .replace('state.l===6', 'state.l===D.attention_shape[0]')
            .replace('attentionLayer<=6', 'attentionLayer<=D.attention_shape[0]')
            .replace('l<=6', 'l<=D.attention_shape[0]')
            .replace('locate(D.default_position,4)', 'locate(D.default_position,Math.min(4,D.attention_shape[0]))')
            .replace('已到 L6，模型没有第7层attention。', '已到最后一层。')
            .replace('D.attention[state.l-1][state.p].slice(0,state.p+1).map(', 'Array.from(D.attention[state.l-1][state.p].subarray(0,state.p+1),')
            .replace('D.attention[attentionLayer-1][state.p].slice(0,state.p+1).map(', 'Array.from(D.attention[attentionLayer-1][state.p].subarray(0,state.p+1),')
            .replace('整个模型最终输出', '自然记录输出')
            .replace("{name:'最终答案'", "{name:'首错输出'")
            .replace('序列最后一个答案 token；本位置无后续记录的输出。', '自然生成的首错输出；此位置没有后续输出。')
            .replace('<a href="#">搜索过程 ↗</a>', '')
            .replace('href="token_explorer.html"', f'href="/depth_attention_20261104/explorer/{model}_yes.html"')
            .replace('href="token_explorer_no.html"', f'href="/depth_attention_20261104/explorer/{model}_no.html"')
            .replace('YES长实例', '可达参考例').replace('NO穷尽实例', '不可达参考例'))
    options = '<option value="0">L0 · embedding</option>' + ''.join(
        f'<option value="{layer}">L{layer}</option>' for layer in range(1, entry['shape'][0] + 1))
    page = re.sub(r'<select id="layer">.*?</select>', f'<select id="layer">{options}</select>', page)
    title = '候选提前结束' if entry['stage'] == 'candidates' else '栈首错'
    precision = 'BF16 显式 attention' if entry['precision'] == 'bf16' else 'FP32 显式 attention'
    intro = (f'自然生成 query {entry["index"]} · R{entry["record"]} · 预测行 #{entry["q"]}。'
             f'自然记录在 #{entry["p"]} 输出 {entry["native"]}，合法下一 token 为 {", ".join(entry["expected"])}。'
             f'{precision} 回放预测 {entry["replay"]}。')
    if entry['native'] == '<STOP>':
        intro += ' 这是缓存中未标记为强制停止的模型输出，发生在栈字段内。'
    if not entry['reproduces_native']:
        intro += ' 显式回放未复现该输出，矩阵展示的是原始自然前缀的回放。'
    page = re.sub(r'<span class="badge">.*?</span>', f'<span class="badge">{model} · {title} · 自然首错</span>', page)
    page = re.sub(r'<(?:div|p) class="intro">.*?</(?:div|p)>', f'<div class="intro">{escape(intro)}</div>', page, flags=re.S)
    foot = '困难图 N100/M200，最终 1M checkpoint。矩阵覆盖原始输入到首错输出的全部位置，分数为原始 attention 权重。'
    page = re.sub(r'<div class="foot">.*?</div>', f'<div class="foot">{foot}</div>', page, flags=re.S)
    page = selector(page, model, case)
    page = page.replace('</html>', '<script src="/early_stop_stack_20261107/explorer.js?v=20261107b"></script></html>')
    path.with_suffix('.html').write_text(page, encoding='utf8')


if __name__ == '__main__':
    tracks = json.loads((R / 'depth_tracks.json').read_text(encoding='utf8'))
    for model, entries in tracks.items():
        for entry in entries:
            build(model, entry)
    print('Built', sum(map(len, tracks.values())), 'native first-error pages')
