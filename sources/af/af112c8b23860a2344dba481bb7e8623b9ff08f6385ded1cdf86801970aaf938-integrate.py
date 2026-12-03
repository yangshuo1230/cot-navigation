from pathlib import Path
import re
R=Path(__file__).resolve().parent;ROOT=R.parent
pages=[ROOT/'attention_long_20261031/token_explorer.html',ROOT/'attention_long_20261031/token_explorer_no.html']
pages+=list((ROOT/'depth_attention_20261104/explorer').glob('*.html'))
pages+=list((ROOT/'base6_natural_errors_20261105/explorer').glob('*.html'))+list((ROOT/'base6_error_patterns_20261105/explorer').glob('*.html'))
for p in pages:
 s=p.read_text(encoding='utf-8')
 s=re.sub(r'<script src="/(?:depth_training_first_errors_20261106|depth_graph_first_errors_20261106)/view.js[^"<>]*"></script>','',s)
 s=s.replace('</html>','<script src="/depth_graph_first_errors_20261106/view.js?v=cross-v1"></script></html>')
 p.write_text(s,encoding='utf-8')
print('Integrated training first-error comparison into',len(pages),'existing explorer pages')
