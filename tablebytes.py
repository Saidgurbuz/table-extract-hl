"""Compatibility import for early users. New projects can import table_extract_hl."""

from table_extract_hl import Layout, extract, extract_batch, extract_with_frame, load

__all__ = ["Layout", "extract", "extract_batch", "extract_with_frame", "load"]

if __name__ == "__main__":
    from table_extract_hl.extract import main

    main()
