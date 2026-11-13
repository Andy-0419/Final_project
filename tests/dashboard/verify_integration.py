"""Real frozen CPU engine and optional real browser, explicitly MOCKED LLM only.

Run: python tests/dashboard/verify_integration.py --browser
No OpenAI requests are performed. Browser checks use installed headless Edge.
"""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
from threading import Event

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from dashboard.app import create_app,launch_options
from dashboard.service import DashboardService
from dashboard.views import policy_panels
from end_to_end.pipeline import ReactionPipeline,sha256
from generator.cluster_prompt_builder import load_representatives
from generator.config import GenerationConfig
from generator.openai_generator import GenerationError
from conversation.history import predictor_turns


MOCK_TEXT='오프라인 UI 검증용 Mock Assistant 응답입니다.'


class MockGenerator:
    config=GenerationConfig()
    def __init__(self): self.calls=[]; self.fail=False; self.hold=False; self.release=Event()
    def generate_response(self,messages):
        self.calls.append(deepcopy(messages))
        if self.fail: raise GenerationError('Mock API failure for retry verification')
        if self.hold and not self.release.wait(30): raise GenerationError('Mock browser test timed out')
        return MOCK_TEXT


class CountedPipeline:
    def __init__(self,pipeline): self.pipeline=pipeline; self.calls=[]; self.last=None; self.deepcopy_attempts=0
    def __deepcopy__(self,memo):
        self.deepcopy_attempts+=1
        raise AssertionError('The preloaded Predictor must not be copied by Gradio')
    def __getattr__(self,name): return getattr(self.pipeline,name)
    def infer_policy(self,turns):
        self.calls.append(deepcopy(turns))
        self.last=self.pipeline.infer_policy(turns)
        return self.last


def browser_checks(service,generator,artifacts):
    from playwright.sync_api import sync_playwright
    app=create_app(service)
    # Use the same local development port range as the production entry point.
    # Some Windows/network policies reject ephemeral high-port localhost probes.
    port=None
    for candidate in range(7865,7880):
        try:
            with socket.socket() as sock: sock.bind(('127.0.0.1',candidate))
            port=candidate; break
        except OSError: continue
    if port is None: raise RuntimeError('No local browser-test port available in 7865..7879')
    try:
        _,url,_=app.launch(server_name='127.0.0.1',server_port=port,share=False,
                           prevent_thread_lock=True,quiet=True,footer_links=[],**launch_options())
    except Exception:
        import httpx
        try:
            response=httpx.get(f'http://127.0.0.1:{port}/',trust_env=False,timeout=10)
            print('LOCAL SERVER DIAGNOSTIC',response.status_code,response.text[:1200],flush=True)
        finally: app.close()
        raise
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel='msedge',headless=True)
            context=browser.new_context(viewport={'width':1920,'height':1080})
            page=context.new_page(); page.goto(url,wait_until='domcontentloaded')
            box=page.locator('#message-input textarea')
            box.wait_for(state='visible',timeout=60000)
            assert page.locator('#inspector').inner_text().count('Awaiting a turn')==1
            assert page.evaluate("document.documentElement.classList.contains('dark')")
            generator.hold=True
            count=len(service.pipeline.calls)
            box.fill('I feel lonely.'); box.press('Enter')
            page.get_by_text('Rank 1 / 16',exact=False).wait_for(timeout=60000)
            assert len(service.pipeline.calls)==count+1
            assert page.get_by_role('button',name='Send ↗',exact=True).is_disabled()
            assert not page.get_by_text(MOCK_TEXT,exact=True).count()
            page.screenshot(path=str(artifacts/'policy_before_mock_llm.png'),full_page=True)
            generator.release.set(); generator.hold=False
            page.get_by_text(MOCK_TEXT,exact=True).wait_for(timeout=30000)
            assert len(service.pipeline.calls)==count+1
            assert page.locator('.probability-track').count()==8
            assert page.locator('.ranking-table tbody tr').count()==4
            box.fill('I miss my friends.'); box.press('Enter')
            page.wait_for_function("document.querySelector('#chat').innerText.split('오프라인 UI 검증용 Mock Assistant 응답입니다.').length >= 3")
            page.wait_for_function("!document.querySelector('#send-btn').disabled")
            assert page.get_by_text('I miss my friends.',exact=True).count()==1
            user_box=page.get_by_text('I miss my friends.',exact=True).bounding_box()
            assistant_box=page.get_by_text(MOCK_TEXT,exact=True).first.bounding_box()
            assert user_box['x']>assistant_box['x']
            assert service.pipeline.calls[-1][-1]==dict(role='user',text='I miss my friends.')
            assert any(t['role']=='agent' for t in service.pipeline.calls[-1])
            metrics={selector:page.locator(selector).first.evaluate('(el) => ({rect:el.getBoundingClientRect().toJSON(), display:getComputedStyle(el).display, visibility:getComputedStyle(el).visibility, color:getComputedStyle(el).color})') for selector in ('#inspector','.reaction-heads','.reaction-group','.ranking-table')}
            (artifacts/'layout_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            for selector in ('.reaction-heads','.ranking-table'):
                assert metrics[selector]['rect']['left']>=metrics['#inspector']['rect']['left']
                assert metrics[selector]['rect']['right']<=metrics['#inspector']['rect']['right']
            page.screenshot(path=str(artifacts/'dashboard_real_cpu_mock_llm.png'),full_page=True)
            other_context=browser.new_context(viewport={'width':1440,'height':900})
            other=other_context.new_page(); other.goto(url,wait_until='domcontentloaded')
            other.locator('#message-input textarea').wait_for(state='visible',timeout=60000)
            assert 'I miss my friends.' not in other.locator('#chat').inner_text()
            assert 'Awaiting a turn' in other.locator('#inspector').inner_text()
            other.locator('#message-input textarea').fill('I got promoted at work today!')
            other.get_by_role('button',name='Send ↗',exact=True).click()
            other.get_by_text(MOCK_TEXT,exact=True).wait_for(timeout=60000)
            assert service.pipeline.calls[-1]==[dict(role='user',text='I got promoted at work today!')]
            page.get_by_role('button',name='Clear Conversation',exact=True).click()
            page.get_by_text('Awaiting a turn',exact=True).wait_for(timeout=15000)
            assert 'I feel lonely.' not in page.locator('#chat').inner_text()
            assert 'I got promoted at work today!' in other.locator('#chat').inner_text()
            generator.fail=True
            box.fill('Can you help me book a hotel?'); box.press('Enter')
            page.get_by_role('button',name='Retry failed turn',exact=True).wait_for(timeout=60000)
            assert page.get_by_text('Can you help me book a hotel?',exact=True).count()==1
            assert page.get_by_text(MOCK_TEXT,exact=True).count()==0
            generator.fail=False
            page.get_by_role('button',name='Retry failed turn',exact=True).click()
            page.get_by_text(MOCK_TEXT,exact=True).wait_for(timeout=60000)
            assert page.get_by_text('Can you help me book a hotel?',exact=True).count()==1
            page.get_by_role('button',name='Clear Conversation',exact=True).click()
            page.get_by_text('Awaiting a turn',exact=True).wait_for(timeout=15000)
            page.screenshot(path=str(artifacts/'cleared_dashboard.png'),full_page=True)
            browser.close()
        return dict(real_browser='headless Microsoft Edge',send_and_enter=True,user_right_assistant_left=True,
                    policy_before_generation=True,top2_to5_only=True,eight_probability_bars=True,
                    multi_turn=True,independent_browser_contexts=True,clear_resets_chat_and_inspector=True,
                    failure_keeps_user_retry_no_duplicate=True,dark_mode=True)
    finally:
        generator.release.set()
        app.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser',action='store_true')
    args=parser.parse_args()
    artifacts=ROOT/'tests/dashboard/artifacts'; artifacts.mkdir(parents=True,exist_ok=True)
    pipeline=ReactionPipeline(device='cpu')
    protected=[pipeline.checkpoint_path,pipeline.vector_path,pipeline.metadata_path,
               ROOT/'generator/cluster_prompt_builder.py',ROOT/'predictor/model.py',ROOT/'predictor/model_c.py',
               ROOT/'predictor/embedding_extractor.py',ROOT/'reward/config.py',ROOT/'reward/scorer.py',ROOT/'policy/selector.py']
    before={str(p.relative_to(ROOT)):sha256(p) for p in protected}
    counted=CountedPipeline(pipeline); generator=MockGenerator()
    results=[]
    with tempfile.TemporaryDirectory() as temp:
        service=DashboardService(counted,generator,load_representatives(),temp)
        try:
            for text in ('I feel lonely.','I got promoted at work today!','Can you help me book a hotel?'):
                expected=pipeline.infer_policy(text)
                token=service.new_token(); n=len(counted.calls)
                frames=list(service.stream(token,text))
                assert len(counted.calls)==n+1
                assert counted.last==expected
                assert (frames[-1]['selected'],frames[-1]['reactions'],frames[-1]['ranking'])==policy_panels(expected,pipeline.metadata)
                assert len(frames)==3 and len(frames[0]['history'])==1 and len(frames[-1]['history'])==2
                results.append(dict(context=text,all_16_rewards_and_predictions_exact=True,
                                    top5_exact=True,selected_action=expected['selected_action_id'],reward=expected['selected_reward'],
                                    single_inference_per_turn=True))
                service.release(token)
            token=service.new_token()
            for i in range(4): list(service.stream(token,f'Multi-turn user {i}'))
            session=service._entry(token).session
            assert counted.calls[-1]==predictor_turns(session.history[:-1])
            assert len(counted.calls[-1])==6 and len(session.history)==8
            report=dict(status='passed',real_predictor=True,device=str(pipeline.device),llm='explicit Mock; no API calls',
                        api_calls=0,models_loaded_once=True,contexts=results,multiturn_context_exact=True,
                        max_context_window=6,browser=browser_checks(service,generator,artifacts) if args.browser else 'not run',
                        protected_hashes=before,protected_unchanged={p:sha256(ROOT/p)==v for p,v in before.items()})
            assert all(report['protected_unchanged'].values())
            assert counted.deepcopy_attempts==0
            (artifacts/'integration_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps(report,ensure_ascii=True,indent=2))
        finally: service.close()


if __name__=='__main__': main()
