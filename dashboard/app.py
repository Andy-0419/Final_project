"""Launch the local Gradio research dashboard: python dashboard/app.py"""
import argparse
import atexit
from html import escape
import logging
import os
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED','False')

from dashboard.service import DashboardService
from dashboard.views import EMPTY_SELECTED,EMPTY_REACTIONS,EMPTY_RANKING


def launch_options():
    import gradio as gr
    theme=gr.themes.Base(font=['Segoe UI','Malgun Gothic','sans-serif'],font_mono=['Consolas','monospace']).set(
        body_background_fill='#0b1018',body_background_fill_dark='#0b1018',
        block_background_fill='#101824',block_background_fill_dark='#101824',
        block_border_color='#263345',block_border_color_dark='#263345',
        body_text_color='#d4dfed',body_text_color_dark='#d4dfed',
        input_background_fill='#111c2a',input_background_fill_dark='#111c2a',
        button_secondary_background_fill='#182334',button_secondary_background_fill_dark='#182334')
    return dict(theme=theme,css=Path(__file__).with_name('style.css').read_text(encoding='utf-8'),
                js="() => { document.documentElement.classList.add('dark'); document.body.classList.add('dark'); }")


def create_app(service):
    """Models live in service; State contains only a per-browser opaque token."""
    import gradio as gr
    def status_html(text,busy=False):
        return f'<div class="turn-status {"busy" if busy else ""}" role="status" aria-live="polite">{escape(text)}</div>'
    def outputs(view):
        active=not view['busy'] and not view['closed'] and not view['retry']
        return (view['history'],view['selected'],view['reactions'],view['ranking'],
                status_html(view['status'],view['busy']),
                gr.update(value='',interactive=active),gr.update(interactive=active),
                gr.update(interactive=not view['busy']),
                gr.update(visible=view['retry'],interactive=view['retry'] and not view['busy']))
    def send(text,token):
        for view in service.stream(token,text): yield outputs(view)
    def retry_turn(token):
        for view in service.stream(token,retry=True): yield outputs(view)
    def clear_turn(token):
        try: new_token,view=service.clear(token)
        except ValueError as exc: raise gr.Error(str(exc)) from None
        return (new_token,*outputs(view))
    def delete_session(token):
        # Keep State's callback a plain function. Gradio deep-copies component
        # config; a bound service method would recursively copy the loaded models.
        service.release(token)
    with gr.Blocks(title='Latent Dialogue Policy · Research Dashboard',analytics_enabled=False,
                   fill_width=True) as app:
        token=gr.State(value=service.new_token,time_to_live=3600,delete_callback=delete_session)
        model=escape(getattr(service.runner.generator.config,'model','configured model'))
        mode=escape(getattr(service.pipeline,'action_mode','raw').upper())
        gr.HTML(f'''<header id="dashboard-header"><div><div class="brand-tag">CONVERSATIONAL INTELLIGENCE / RESEARCH DEMO</div>
<h1>LATENT DIALOGUE POLICY</h1><p>Research Dashboard · Action selection before response generation</p></div>
<div class="system-tag"><span>●</span> K = 16 &nbsp; / &nbsp; {mode} &nbsp; / &nbsp; {model}</div></header>''')
        with gr.Row(elem_id='main-grid'):
            with gr.Column(scale=7,min_width=350,elem_id='conversation-panel'):
                gr.HTML('<div class="panel-title"><h3>Conversation</h3><span>MULTI-TURN SESSION</span></div>')
                chat=gr.Chatbot(value=[],show_label=False,elem_id='chat',height='calc(100vh - 550px)',
                                min_height=360,layout='bubble',buttons=[],sanitize_html=True,
                                placeholder='<div class="chat-empty"><strong>A conversation, one action at a time.</strong><p>메시지를 보내고 선택 과정과 예측 반응을 관찰하세요.<br>아직 대화나 모델 예측이 생성되지 않았습니다.</p></div>')
                with gr.Row(elem_id='composer'):
                    message=gr.Textbox(placeholder='메시지를 입력하세요…',show_label=False,label='Message',
                                       lines=1,max_lines=4,scale=6,elem_id='message-input')
                    send_button=gr.Button('Send ↗',variant='primary',scale=1,min_width=90,elem_id='send-btn')
                with gr.Row():
                    clear_button=gr.Button('Clear Conversation',size='sm',elem_id='clear-btn')
                    retry_button=gr.Button('Retry failed turn',size='sm',visible=False)
                status=gr.HTML(status_html('Ready · 메시지를 입력하면 새 세션을 시작합니다.'))
            with gr.Column(scale=5,min_width=330,elem_id='inspector'):
                gr.HTML('<div class="panel-title"><h3>Policy Inspector</h3><span>LIVE INFERENCE</span></div>')
                selected=gr.HTML(EMPTY_SELECTED)
                gr.HTML('<div class="section-heading">PREDICTED REACTION · SELECTED ACTION</div>')
                reactions=gr.HTML(EMPTY_REACTIONS)
                gr.HTML('<div class="section-heading">TOP ACTION RANKING · #2–#5</div>')
                ranking=gr.HTML(EMPTY_RANKING)
                gr.HTML('<p class="dashboard-note">Reaction은 다음 사용자에 대한 모델 예측입니다. Reward는 휴리스틱 점수이며 행동의 인과적 효과나 최적성을 보장하지 않습니다.</p>')
        ui_outputs=[chat,selected,reactions,ranking,status,message,send_button,clear_button,retry_button]
        event_options=dict(concurrency_id='e2e-turn',concurrency_limit=1,trigger_mode='once',
                           show_progress='minimal',api_visibility='private',stream_every=.05)
        gr.on([send_button.click,message.submit],send,[message,token],ui_outputs,**event_options)
        retry_button.click(retry_turn,[token],ui_outputs,**event_options)
        clear_button.click(clear_turn,[token],[token,*ui_outputs],concurrency_id='e2e-turn',
                           concurrency_limit=1,trigger_mode='once',api_visibility='private')
        # Chatbot also has a built-in clear control. Route it through the same
        # session reset so visible chat and Predictor history cannot diverge.
        chat.clear(clear_turn,[token],[token,*ui_outputs],concurrency_id='e2e-turn',
                   concurrency_limit=1,trigger_mode='once',api_visibility='private')
    app.queue(default_concurrency_limit=1,max_size=32)
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=7860)
    parser.add_argument('--device',choices=('cpu','cuda','auto'),default='cpu')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--action-mode',choices=('raw','normalized','medoid'),default='raw')
    parser.add_argument('--context-encoder',default=None)
    parser.add_argument('--llm-model',default='gpt-4.1')
    parser.add_argument('--temperature',type=float,default=.5)
    parser.add_argument('--omit-temperature',action='store_true')
    parser.add_argument('--max-output-tokens',type=int,default=512)
    parser.add_argument('--timeout',type=float,default=60.)
    parser.add_argument('--llm-history-messages',type=int,default=None)
    parser.add_argument('--log-dir',default='logs/conversations')
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    # Import the package before Keras/Torch-facing modules to retain the torch backend.
    from end_to_end.pipeline import ReactionPipeline
    from end_to_end.config import ROOT
    from generator.config import GenerationConfig
    from generator.openai_generator import OpenAIGenerator
    from generator.cluster_prompt_builder import load_representatives
    import torch
    device=args.device
    if device in ('auto','cuda'):
        device='cuda' if torch.cuda.is_available() else 'cpu'
    pipeline=ReactionPipeline(device=device,threads=args.threads,action_mode=args.action_mode,
                              context_encoder=args.context_encoder)
    config=GenerationConfig(model=args.llm_model,temperature=None if args.omit_temperature else args.temperature,
                            max_output_tokens=args.max_output_tokens,timeout=args.timeout,
                            llm_history_messages=args.llm_history_messages)
    service=DashboardService(pipeline,OpenAIGenerator(config),load_representatives(),args.log_dir)
    atexit.register(service.close)
    app=create_app(service)
    app.launch(server_name=args.host,server_port=args.port,share=False,show_error=False,
               blocked_paths=[str(ROOT/'.env'),str(ROOT/'logs'),str(ROOT/'predictor'),str(ROOT/'end_to_end/assets')],
               footer_links=[],**launch_options())


if __name__=='__main__': main()
