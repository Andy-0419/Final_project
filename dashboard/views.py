"""Display-only formatting: no Reward calculation, selection or renormalization."""
from html import escape

EMPTY_SELECTED='''<section class="selected-card empty-card"><div class="eyebrow">SELECTED ACTION</div>
<h2>Awaiting a turn</h2><p>메시지를 보내면 선택된 행동과 예측 반응을 표시합니다.</p></section>'''
EMPTY_REACTIONS='<div class="empty-reactions">문맥 인코딩 → 16개 Action 평가 → Greedy 선택</div>'
EMPTY_RANKING='<p class="muted ranking-empty">선택 결과가 아직 없습니다.</p>'


def probability_bar(label,value,kind='',strongest=False):
    percent=float(value)*100  # Original value is never changed; presentation only.
    return f'''<div class="probability-row {'strongest' if strongest else ''}">
<div class="probability-label"><span>{escape(label)}</span><strong>{percent:.2f}%</strong></div>
<div class="probability-track" role="progressbar" aria-label="{escape(label)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent:.8f}">
<div class="probability-fill {kind}" style="width:{percent:.8f}%"></div></div></div>'''


def reaction_html(prediction):
    eng=prediction['engagement_probabilities']; val=prediction['valence_probabilities']
    eng_top=max(range(3),key=lambda i:eng[i]); val_top=max(range(3),key=lambda i:val[i])
    parts=[f'''<section class="reaction-group expansion"><div class="reaction-heading"><span>Expansion</span>
<strong>{prediction['expansion']:+.4f}</strong></div><p>다음 사용자 발화량의 로그 변화 · 회귀값</p></section>''',
           '<section class="reaction-group">'+probability_bar('Question',prediction['question_probability'])+
           '<p>다음 사용자 발화의 질문 포함 확률</p></section>',
           '<section class="reaction-group">'+probability_bar('Termination',prediction['termination_probability'],'termination')+
           '<p>다음 사용자 발화 미관측 확률 · 명시적 종료 의도와 다름</p></section>']
    for title,labels,values,top,kind in [('Engagement',['Disengaged','Managing','Engaged'],eng,eng_top,'engagement'),
                                        ('Valence',['Negative','Neutral','Positive'],val,val_top,'valence')]:
        parts.append(f'<section class="reaction-group"><h4>{title}<small>3-class distribution</small></h4>')
        parts.extend(probability_bar(label,value,kind,i==top) for i,(label,value) in enumerate(zip(labels,values)))
        parts.append('</section>')
    return '<div class="reaction-heads">'+''.join(parts)+'</div>'


def policy_panels(decision,metadata):
    """Use selector ranking as returned; only the selected Action's Heads are exposed."""
    action=decision['selected_action_id']
    ranked=decision['ranked_actions']
    if len(ranked)!=16 or ranked[0]['action_id']!=action:
        raise ValueError('Unexpected original Policy ranking contract')
    label=metadata[action].get('label_for_humans_only','해석 자료 없음')
    selected=f'''<section class="selected-card"><div class="eyebrow">SELECTED ACTION <span>Rank 1 / 16</span></div>
<div class="selection-line"><h2>Cluster {action:02d}</h2><div class="reward-number"><small>FINAL REWARD</small><strong>{decision['selected_reward']:.6f}</strong></div></div>
<div class="interpretation"><small>Cluster Interpretation · 사후 분석</small><p>{escape(label)}</p></div></section>'''
    rows=''.join(f'<tr><td>#{a["rank"]}</td><td>Cluster {a["action_id"]:02d}</td><td>{a["reward"]:.6f}</td></tr>' for a in ranked[1:5])
    ranking='<table class="ranking-table"><thead><tr><th>Rank</th><th>Cluster</th><th>Reward</th></tr></thead><tbody>'+rows+'</tbody></table>'
    return selected,reaction_html(decision['selected_reaction_prediction']),ranking
