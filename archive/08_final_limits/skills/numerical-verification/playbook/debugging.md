# When a command fails
1. Read the whole error, not only its last line, and look at the script lines it points to (print them if needed).
2. State the root cause in one sentence before you change code. If you cannot, print the types, shapes or values at
   the failing spot and run again. Do not guess.
3. Search the whole script for the same pattern and fix every occurrence in the same step (edit_file with
   replace_all, or several edits in one reply), then run again. Fixing one line and re-running to meet the next
   identical bug wastes requests.
4. If the same error returns after your fix, your diagnosis was wrong. Re-read the data (column names, dtypes,
   units, shapes) before rewriting code.
