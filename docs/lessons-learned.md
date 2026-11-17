# Lessons learned

- Check for shortcuts early. Text length alone separated the classes until texts were cut to 100 words.
- Split by `source_id`, not by row, or the model matches topics instead of style.
- Verify dataset labels. RAID `gpt3` is `text-davinci-002`, not base GPT-3.
- Accuracy can hide failure. Recall per class shows which class a detector misses, AUROC shows whether any signal exists at all, bootstrap intervals show whether a gap is real.
