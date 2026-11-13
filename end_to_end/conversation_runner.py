"""Orchestrate frozen policy and generator without mixing prompts into history."""
from conversation.history import ContextConfig, build_predictor_context, predictor_turns
from generator.cluster_prompt_builder import build_prompt


class ConversationRunner:
    def __init__(self,pipeline,generator,representatives,context_config=None):
        self.pipeline=pipeline; self.generator=generator
        self.representatives=representatives
        self.context_config=context_config or ContextConfig()

    def respond(self,session,text=None,show_prompt=False,on_policy=None):
        """Run one turn; optional observer exposes the existing decision before LLM generation.

        CLI callers retain the same default execution and return schema. The
        observer must not change the decision/context or perform model inference.
        """
        if text is not None and not session.add_user(text): return None
        if session.pending is None: raise ValueError('No pending turn to generate')
        try:
            turns=predictor_turns(session.history,self.context_config)
            serialized=build_predictor_context(session.history,self.context_config)
            context_info=dict(predictor_context=serialized,context_window_size=len(turns),
                              context_format=self.context_config.context_format,history_length=len(session.history),
                              context_max_tokens=self.context_config.max_tokens)
            # Structured input avoids wrapping 'user: ...' again as one user message.
            decision=self.pipeline.infer_policy(turns)
            session.emit('policy_decision',**context_info,policy=decision)
            prompt=build_prompt(session.history,decision['selected_action_id'],self.pipeline.metadata,
                                self.representatives,self.generator.config.llm_history_messages)
            session.emit('generation_request',**context_info,**prompt,generation_config=self.generator.config.public_dict())
            if show_prompt:
                import json
                print(json.dumps(prompt['messages'],ensure_ascii=False,indent=2))
            if on_policy is not None:
                on_policy(decision,context_info)
            response=self.generator.generate_response(prompt['messages'])
            metadata={**context_info,'context_used':serialized,'selected_action_id':decision['selected_action_id'],
                      'action_mode':decision['action_mode'],'reward':decision['selected_reward'],
                      'reaction_prediction':decision['selected_reaction_prediction'],
                      'reward_components':decision['selected_reward_components'],
                      **{k:v for k,v in prompt.items() if k!='messages'}}
            session.commit_assistant(response,metadata)
            return {'policy':decision,'prompt':prompt,'response':response,'context':context_info}
        except Exception as exc:
            # Only a safe error type is persisted; provider details/credentials are excluded.
            session.emit('error',error_type=type(exc).__name__,retryable=True,assistant_committed=False)
            raise
