# OpenAI API Key Configuration

This application requires an OpenAI API key to function. Here are the secure ways to configure it:

## Option 1: Environment Variable (Recommended for Local Development)

1. Create a `.env` file in the project root directory:
```bash
# .env
OPENAI_API_KEY=your-actual-api-key-here
```

2. Or set the environment variable directly:
```bash
export OPENAI_API_KEY="your-actual-api-key-here"
```

## Option 2: Streamlit Secrets (Recommended for Deployment)

1. Create `.streamlit/secrets.toml` in the project root:
```toml
# .streamlit/secrets.toml
OPENAI_API_KEY = "your-actual-api-key-here"
```

## Option 3: Manual Entry (Development Only)

If neither of the above options are configured, the application will prompt you to enter the API key manually in the sidebar. This is the least secure option and should only be used for development.

## Getting Your OpenAI API Key

1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
2. Sign in to your account
3. Click "Create new secret key"
4. Copy the generated key
5. Use it in one of the configuration methods above

## Security Notes

- **Never commit API keys to version control**
- The `.env` and `.streamlit/secrets.toml` files are already in `.gitignore`
- Keep your API keys secure and don't share them
- Regularly rotate your API keys for better security

## Testing Your Configuration

When you run the application, you should see:
- ✅ No API key prompts in the sidebar (if configured securely)
- ❌ Warning message if API key is not found