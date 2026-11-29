"""Production battle protocol, distinct from recorder-alignment truncation."""
PROTOCOL={'schema':1,'game_version':'1.1.9','max_simulated_seconds':180,
          'event_limit':None,'logging':'canonical-full','unfinished':'reject',
          'paired_partial_round':'discard','oracle_source':'oracle'}

def configure(engine):
    # None means a natural combat terminus, not a fabricated enormous cap.
    engine._formal_ev_gate=float('inf')
