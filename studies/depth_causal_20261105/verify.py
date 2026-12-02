from run import *
def main():
 models=json.loads((PREV/'models.json').read_text());cfg=a.load_config([Path(models[0]['checkpoint']).parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);store=a.ContextStore(ROOT/cfg.data.root);records={};all_rows=json.loads((OUT/'semantic_results.json').read_text())+json.loads((OUT/'controls.semantic_results.json').read_text());originals={}
 for r in all_rows:
  key=r['index'],r['record']
  if key not in records:
   data=store.render(r['index'],'dfs_state',tok);seq=data.tokens[:-1];rr=a.parse(seq,data.prompt_len,tok);current=rr[r['record']-1];records[key]=(seq[:current['b']+1],data.prompt_len,current,rr)
  prefix,P,current,past=records[key];v=tok.id(r['excluded']);w=tok.id(r['alternate']);edited=prefix[:]
  assert hashlib.sha256(np.asarray(prefix,dtype=np.int64).tobytes()).hexdigest()==r['original_prefix_hash']
  for p in r['edited_positions']:
   assert edited[p] in [v,w];edited[p]=w if edited[p]==v else v
  assert hashlib.sha256(np.asarray(edited,dtype=np.int64).tobytes()).hexdigest()==r['input_hash']
  c=r['condition']
  if c=='baseline':assert not r['edited_positions'];originals[r['model'],r['index']]=r['output']
  if c=='current_visited_only':assert all(current['a']<p<current['b'] for p in r['edited_positions'])
  if c.startswith('history_'):assert all(P<=p<current['start'] for p in r['edited_positions'])
  if c in ['current_edge_only','paired_graph_only']:assert all(p<P-4 for p in r['edited_positions'])
  if c=='paired_history_only':assert all(p>=P for p in r['edited_positions'])
  assert r['no_activation_hooks']
 for model in models:assert hashlib.sha256(Path(model['checkpoint']).read_bytes()).hexdigest()==model['sha256']
 checks=json.loads((OUT/'checks.json').read_text())+json.loads((OUT/'fresh.checks.json').read_text());assert all(r['same_prediction'] for r in checks)
 goalcheck=json.loads((OUT/'goal_patch_validation.json').read_text());result=dict(passed=True,checkpoint_hashes=8,input_prefix_hashes_verified=len(all_rows),input_and_activation_arms_separate=True,full_forward_comparisons=sum(r.get('full_check',False) for r in checks),receiver_shams=sum(not r.get('full_check',False) for r in checks),maximum_logit_error=max(r['error'] for r in checks),all_comparison_predictions_match=True,goal_shams=goalcheck['shams'],goal_maximum_error=goalcheck['max_error'],history_restoration='Only q written and restored; full-prefix comparisons plus shams. No claim of independent bytewise hash of every cache position.')
 save('validation',result);print(json.dumps(result))
if __name__=='__main__':main()
