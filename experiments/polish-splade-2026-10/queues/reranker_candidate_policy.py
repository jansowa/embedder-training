"""Accept exact reproduction or the user's approval bound to one reconstructed archive."""


def validate_candidate_proof(proof):
    if proof['rows'] != 20292 or proof['pools'] != {'default':11627,'squadv2-v2':18569,'karoljez-strict_fast_v1':24409}:
        raise ValueError('Candidate row count or passage pools differ')
    if not proof['mismatch_rows']:
        return
    approval=proof.get('user_approval',{})
    if approval.get('decision') != 'accepted_reconstructed_5070_candidates':
        raise ValueError('Nonidentical reconstruction needs explicit user approval')
    for key in ['archive_sha256','baseline_sha256','miner_sha256','input_sha256']:
        if not proof.get(key) or approval.get(key) != proof[key]:
            raise ValueError('Approval is not bound to this candidate archive: '+key)
